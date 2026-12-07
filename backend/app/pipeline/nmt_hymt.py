"""HY-MT1.5-1.8B OpenVINO INT4 translator (SOTA offline ZH<->EN).

Model: ``models/nmt/hy-mt1.5-1.8b-int4-ov/`` (Tencent-Hunyuan/HY-MT1.5-1.8B,
INT4 weight-quantised OpenVINO IR), executed through
``openvino_genai.LLMPipeline(model_dir, device)``.

Design notes
------------
* ``device_preference`` lets the caller measure ``"GPU"`` (Intel Arc 140T) vs
  ``"CPU"`` (AVX-VNNI INT4) instead of guessing. GPU is *not* the default
  because the first Arc compile can take tens of seconds and would stall the
  live path; the default order is CPU then GPU.
* Greedy decoding only (``num_beams=1``). ``do_sample`` does not exist on
  OpenVINO 2026.1's ``GenerationConfig``; greedy is the default and is both the
  fastest and the least hallucination-prone option.
* The chat template shipped with the IR is preferred; a plain instruction
  prompt is the fallback. Post-processing strips quotes, prefixes and any
  echoed prompt, because a 1.8B model *will* occasionally preface its answer.

Everything degrades to ``available=False``; ``translate`` then returns ``""``.
"""
from __future__ import annotations

import re
import threading
import time
from pathlib import Path
from typing import Any, Iterable, Sequence

from .contracts import detect_lang

__all__ = ["HyMtOpenVinoTranslator", "HYMT_INSTRUCTION_TEMPLATES"]

_REPO_ROOT = Path(__file__).resolve().parents[3]

# Faithful ultra-compact templates (minimizes prefill tokens on 8B Arc GPU while staying strict)
HYMT_INSTRUCTION_TEMPLATES: dict[tuple[str, str], str] = {
    ("zh", "en"): (
        "Translate faithfully and concisely into English. Keep exact numbers and names. Output ONLY the translation:\n\n{text}"
    ),
    ("en", "zh"): (
        "将以下英文忠实、自然地译为简体中文，不增补不解释，只输出译文：\n\n{text}"
    ),
}

_LANG_NAMES = {"zh": "Chinese", "en": "English"}

_QUOTE_PAIRS = (
    ('"', '"'), ("'", "'"), ("“", "”"), ("‘", "’"), ("「", "」"), ("『", "』"),
)

_PREFIX_NOISE = re.compile(
    r"^(?:translation|translated text|译文|翻译|输出|answer|result)\s*[:：]\s*",
    re.IGNORECASE,
)
_MARKDOWN_FENCE = re.compile(r"^```[a-zA-Z]*\s*|\s*```$")
_EN_LARGE_NUM_RE = re.compile(
    r"\b(\d+(?:,\d{3})*(?:\.\d+)?)\s*(thousand|million|billion|trillion)\b",
    re.IGNORECASE,
)


def _format_zh_large_number(num_str: str, unit: str) -> str | None:
    """Exact mathematical conversion for English large numbers to Chinese units
    (eliminates 1.8B order-of-magnitude slips like '23 million' -> '230万')."""
    try:
        val = float(num_str.replace(",", ""))
    except ValueError:
        return None
    u = unit.lower()
    if u == "thousand":
        total = val * 1_000.0
    elif u == "million":
        total = val * 1_000_000.0
    elif u == "billion":
        total = val * 1_000_000_000.0
    elif u == "trillion":
        total = val * 1_000_000_000_000.0
    else:
        return None

    def _fmt(x: float) -> str:
        if abs(x - round(x)) < 1e-6:
            return str(int(round(x)))
        return f"{x:.2f}".rstrip("0").rstrip(".")

    if total >= 1e12:
        return f"{_fmt(total / 1e12)}万亿"
    if total >= 1e8:
        return f"{_fmt(total / 1e8)}亿"
    if total >= 1e4:
        return f"{_fmt(total / 1e4)}万"
    return _fmt(total)


def _extract_en_number_hints(text: str) -> list[str]:
    hints: list[str] = []
    seen: set[str] = set()
    for m in _EN_LARGE_NUM_RE.finditer(text or ""):
        phrase = m.group(0).strip()
        key = phrase.lower()
        if key in seen:
            continue
        zh = _format_zh_large_number(m.group(1), m.group(2))
        if zh:
            seen.add(key)
            hints.append(f"{phrase}={zh}")
    return hints


class HyMtOpenVinoTranslator:
    """OpenVINO GenAI HY-MT1.5-1.8B INT4 bidirectional translator."""

    name = "hy-mt1.5-1.8b-int4-ov"
    quant = "int4"

    def __init__(
        self,
        model_dir: str | Any | None = None,
        *,
        device: str | None = None,
        device_preference: Sequence[str] | None = None,
        max_new_tokens_cap: int = 256,
        min_new_tokens: int = 48,
        repetition_penalty: float = 1.02,
        use_chat_template: bool = True,
        warmup: bool = False,
        enable_glossary_in_prompt: bool = True,
    ) -> None:
        self.requested_device = device
        self.device_preference = list(
            device_preference or ([device] if device else ["GPU", "CPU"])
        )
        self.max_new_tokens_cap = int(max_new_tokens_cap)
        self.min_new_tokens = int(min_new_tokens)
        self.repetition_penalty = float(repetition_penalty)
        self.use_chat_template = bool(use_chat_template)
        self.enable_glossary_in_prompt = bool(enable_glossary_in_prompt)

        self.model_dir: Path | None = None
        self.is_qwen3 = False
        self.is_large_model = False
        self.device = ""
        self.load_error = ""
        self.engine = ""
        self._pipe: Any = None
        self._ov: Any = None
        self._hf_tok: Any = None
        self._genai: Any = None
        self._lock = threading.Lock()

        self.calls = 0
        self.failures = 0
        self.empty_outputs = 0
        self.total_ms = 0.0
        self.total_chars_out = 0

        resolved = self._resolve_model(model_dir)
        if resolved is not None:
            self.model_dir = resolved
            low_name = resolved.name.lower()
            self.name = resolved.name
            self.is_qwen3 = "qwen3" in low_name
            self.is_large_model = any(tag in low_name for tag in ("7b", "8b", "9b", "12b", "14b"))
            self._build()
            if warmup and self.available:
                self.warmup()

    # -- discovery --------------------------------------------------------
    @staticmethod
    def _looks_like_ov_ir(path: Path) -> bool:
        if not path.is_dir():
            return False
        xml_p = path / "openvino_model.xml"
        bin_p = path / "openvino_model.bin"
        if xml_p.is_file() and bin_p.is_file() and bin_p.stat().st_size > 50_000_000:
            return True
        return False

    @classmethod
    def _resolve_model(cls, model_dir: str | Any | None) -> Path | None:
        if model_dir:
            path = Path(model_dir)
            if cls._looks_like_ov_ir(path):
                return path
            if path.is_dir():
                for child in sorted(p for p in path.iterdir() if p.is_dir()):
                    if cls._looks_like_ov_ir(child):
                        return child
            return None
        root = _REPO_ROOT / "models"
        for rel in (
            "nmt/qwen3-8b-int4-ov",
            "nmt/hy-mt1.5-7b-int4-ov",
            "nmt/hy-mt1.5-1.8b-int4-ov",
            "nmt/hy-mt1.5-1.8b-int4",
            "hymt/hy-mt1.5-1.8b-int4-ov",
        ):
            candidate = root / rel
            if cls._looks_like_ov_ir(candidate):
                return candidate
        try:
            for candidate in sorted(root.glob("**/hy-mt*")):
                if cls._looks_like_ov_ir(candidate):
                    return candidate
        except OSError:
            pass
        return None

    # -- build ------------------------------------------------------------
    def _build(self) -> None:
        try:
            import openvino_genai  # type: ignore
        except Exception as exc:
            self.load_error = f"openvino_genai unavailable: {exc}"
            return
        self._genai = openvino_genai

        cache_dir = _REPO_ROOT / "models" / ".ov_cache"
        try:
            cache_dir.mkdir(parents=True, exist_ok=True)
        except OSError:
            pass

        errors: list[str] = []
        for device in self._device_order():
            ov_props: dict[str, Any] = {
                "CACHE_DIR": str(cache_dir),
                "PERFORMANCE_HINT": "LATENCY",
                "KV_CACHE_PRECISION": "u8",
                "INFERENCE_PRECISION_HINT": "f16",
                "DYNAMIC_QUANTIZATION_GROUP_SIZE": "64",
            }
            try:
                pipe = openvino_genai.LLMPipeline(str(self.model_dir), device, **ov_props)
            except Exception:
                try:
                    pipe = openvino_genai.LLMPipeline(str(self.model_dir), device)
                except Exception as exc:
                    errors.append(f"{device}: {exc}")
                    continue
            self._pipe = pipe
            self.device = device
            self.engine = f"{self.name}@{device}"
            self.load_error = ""
            try:
                import openvino as ov
                from transformers import AutoTokenizer

                self._ov = ov
                try:
                    self._hf_tok = AutoTokenizer.from_pretrained(
                        str(self.model_dir), local_files_only=True, fix_mistral_regex=True
                    )
                except TypeError:
                    self._hf_tok = AutoTokenizer.from_pretrained(str(self.model_dir), local_files_only=True)
            except Exception:
                self._hf_tok = None
            return
        self._pipe = None
        self.load_error = "; ".join(errors) or "LLMPipeline init failed"

    def _device_order(self) -> list[str]:
        order: list[str] = []
        for device in self.device_preference:
            if device and device not in order:
                order.append(str(device))
        for device in ("CPU", "GPU", "AUTO"):
            if device not in order:
                order.append(device)
        return order

    # -- properties -------------------------------------------------------
    @property
    def available(self) -> bool:
        return self._pipe is not None

    def model_info(self) -> dict[str, Any]:
        return {
            "engine": self.engine or self.name,
            "available": self.available,
            "model_dir": str(self.model_dir or ""),
            "device": self.device,
            "device_preference": self.device_preference,
            "quant": self.quant,
            "calls": self.calls,
            "failures": self.failures,
            "empty_outputs": self.empty_outputs,
            "mean_ms": round(self.total_ms / self.calls, 2) if self.calls else 0.0,
            "mean_chars": round(self.total_chars_out / self.calls, 1) if self.calls else 0.0,
            "load_error": self.load_error,
        }

    # -- prompt -----------------------------------------------------------
    def build_prompt(
        self,
        text: str,
        src_lang: str,
        tgt_lang: str,
        glossary_hints: Iterable[str] | None = None,
        context_history: Sequence[tuple[str, str]] | None = None,
    ) -> str:
        template = HYMT_INSTRUCTION_TEMPLATES.get((src_lang, tgt_lang))
        if template is None:
            target_name = _LANG_NAMES.get(tgt_lang, tgt_lang)
            template = (
                f"Translate the following segment into {target_name}, without "
                "additional explanation.\n\n{text}"
            )
        head, sep, body = template.partition("\n\n")
        extra_rules: list[str] = []
        if "<T" in text and ">" in text:
            extra_rules.append("Keep placeholder tags like <T0>, <T1> unchanged.")
        if self.enable_glossary_in_prompt and glossary_hints:
            hints = [h.strip() for h in glossary_hints if h and h.strip()]
            if hints:
                joined = "; ".join(dict.fromkeys(hints))[:300]
                if tgt_lang == "zh":
                    extra_rules.append(f"必须使用以下术语：{joined}。")
                else:
                    extra_rules.append(f"Use these exact terms: {joined}.")
        if src_lang == "en" and tgt_lang == "zh":
            num_hints = _extract_en_number_hints(text)
            if num_hints:
                extra_rules.append(f"数字换算参考：{'，'.join(num_hints)}。")
        # Do NOT inject previous translation text into the prompt: even 8B models can echo
        # the previous translation verbatim on short/fragmented clauses (observed on #10 #16),
        # and omitting it cuts prefill tokens by ~45% for faster live TTFT.
        _ = context_history
        header = f"{head} {' '.join(extra_rules)}".strip() if extra_rules else head
        return f"{header}{sep}{body}".format(text=text.strip())

    def _apply_chat_template(self, prompt: str) -> str:
        if not self.use_chat_template:
            return prompt
        history = [{"role": "user", "content": prompt}]
        if self._hf_tok is not None and hasattr(self._hf_tok, "apply_chat_template"):
            if self.is_qwen3:
                try:
                    rendered = self._hf_tok.apply_chat_template(
                        history, tokenize=False, add_generation_prompt=True, enable_thinking=False
                    )
                    if isinstance(rendered, str) and rendered.strip():
                        return rendered
                except Exception:
                    pass
            try:
                rendered = self._hf_tok.apply_chat_template(history, tokenize=False, add_generation_prompt=True)
                if isinstance(rendered, str) and rendered.strip():
                    return rendered
            except Exception:
                pass
        try:
            tokenizer = self._pipe.get_tokenizer()
        except Exception:
            return prompt
        apply = getattr(tokenizer, "apply_chat_template", None)
        if not callable(apply):
            return prompt
        for kwargs in (
            {"add_generation_prompt": True},
            {"add_generation_prompt": True, "chat_template": ""},
        ):
            try:
                rendered = apply(history, **kwargs)
                if isinstance(rendered, str) and rendered.strip():
                    return rendered
            except Exception:
                continue
        return prompt

    # -- generation config ------------------------------------------------
    def _make_config(self, text: str, src_lang: str = "en", tgt_lang: str = "zh") -> Any:
        # Direction-calibrated tight token budget prevents runaway babbling on short turns.
        if tgt_lang == "zh":
            est = max(24, int(len(text) * 0.9) + 20)
        else:
            est = max(28, int(len(text) * 2.2) + 24)
        budget = min(self.max_new_tokens_cap, est)
        config = self._genai.GenerationConfig()
        # Greedy: num_beams == 1 is the deterministic, fastest mode in 2026.1.
        for attr, value in (
            ("max_new_tokens", budget),
            ("num_beams", 1),
            ("repetition_penalty", self.repetition_penalty),
            ("ignore_eos", False),
            ("include_stop_str_in_output", False),
        ):
            try:
                setattr(config, attr, value)
            except Exception:
                continue
        # Not present in every drop of openvino_genai; harmless when absent.
        for attr, value in (("do_sample", False), ("apply_chat_template", False)):
            try:
                setattr(config, attr, value)
            except Exception:
                continue
        try:
            # Ensure both HY-MT1.5 and Qwen3 EOS / end-of-turn special token IDs terminate generation.
            stops: set[int] = {120020, 120001, 120008, 151645, 151643}
            if self._hf_tok is not None and self._hf_tok.eos_token_id is not None:
                stops.add(int(self._hf_tok.eos_token_id))
            config.stop_token_ids = stops
        except Exception:
            pass
        return config, budget

    @staticmethod
    def _is_hallucinated(source: str, output: str, src_lang: str, tgt_lang: str) -> bool:
        """Detect prompt-echo, snowballing over-generation, or repetition loops."""
        out = (output or "").strip()
        src = (source or "").strip()
        if not out:
            return False
        low = out.lower()
        if any(marker in low for marker in (" -> ", " | ", "previous context", "translate the following")):
            return True
        # Target-script integrity: reject leaked Korean Hangul or Japanese Kana in ZH/EN outputs
        # when the source text did not contain them (observed in #10: "亚欧集团의 존 리브").
        if tgt_lang in ("zh", "en"):
            if re.search(r"[\uac00-\ud7af\u3040-\u30ff]", out) and not re.search(r"[\uac00-\ud7af\u3040-\u30ff]", src):
                return True
        if tgt_lang == "zh":
            max_chars = max(42, int(len(src) * 1.65) + 12)
        else:
            max_chars = max(90, int(len(src) * 5.5) + 24)
        if len(out) > max_chars:
            return True
        # Short-unit character/token repetition loop check (e.g. "早上好早早早早早早早")
        if re.search(r"([^\s\d.,!?。，！？]{1,4})\1{3,}", out):
            return True
        # Longer-span repetition loop check: any 10-char chunk appearing >= 3 times
        if len(out) >= 36:
            step = 10
            for i in range(0, min(len(out) - step, 120), 5):
                sub = out[i : i + step]
                if sub.strip() and out.count(sub) >= 3:
                    return True
        return False

    # -- output cleanup ---------------------------------------------------
    @staticmethod
    def _extract_text(result: Any) -> str:
        if result is None:
            return ""
        if isinstance(result, str):
            return result
        for attr in ("texts", "output_texts", "text"):
            value = getattr(result, attr, None)
            if value is None:
                continue
            if isinstance(value, (list, tuple)):
                return str(value[0]) if value else ""
            return str(value)
        try:
            return str(result)
        except Exception:
            return ""

    @staticmethod
    def clean_output(text: str, source_text: str = "") -> str:
        """Strip echoed prompts, fences, prefixes and wrapping quotes."""
        if not text:
            return ""
        out = text.strip()
        # Strip any residual Qwen3 thinking blocks if ever emitted
        out = re.sub(r"<think>.*?</think>", "", out, flags=re.DOTALL).strip()
        out = _MARKDOWN_FENCE.sub("", out).strip()

        # Drop a leading verbatim echo of the instruction block.
        if source_text and out.startswith(source_text.strip()) and len(out) > len(source_text) + 2:
            out = out[len(source_text.strip()):].lstrip(" \n:：")

        # A small model may re-emit the instruction heading.
        head, sep, tail = out.partition("\n")
        if head and ("translate" in head.lower() or "翻译" in head) and tail.strip():
            out = tail.strip()

        for _ in range(2):
            out = _PREFIX_NOISE.sub("", out).strip()

        for opening, closing in _QUOTE_PAIRS:
            if len(out) >= 2 and out.startswith(opening) and out.endswith(closing):
                out = out[len(opening):-len(closing)].strip()

        out = re.sub(r"<\|[^|]*\|>", "", out)
        out = re.sub(r"[ \t]{2,}", " ", out)
        return out.strip()

    # -- translate --------------------------------------------------------
    def translate(
        self,
        text: str,
        src_lang: str | None = None,
        tgt_lang: str | None = None,
        glossary_hints: Sequence[str] | None = None,
        context_history: Sequence[tuple[str, str]] | None = None,
    ) -> str:
        """Translate one segment. Returns ``""`` when unavailable (never raises)."""
        source = (text or "").strip()
        if not source:
            return ""
        src = src_lang or detect_lang(source)
        tgt = tgt_lang or ("en" if src == "zh" else "zh")
        if src == tgt:
            return source
        if not self.available:
            self.failures += 1
            return ""

        prompt = self._apply_chat_template(
            self.build_prompt(source, src, tgt, glossary_hints, context_history=None)
        )
        config, _budget = self._make_config(source, src, tgt)

        t0 = time.perf_counter()
        raw = self._run_single(prompt, config)
        if raw is None:
            return ""

        cleaned = self.clean_output(raw, source)
        if cleaned and self._is_hallucinated(source, cleaned, src, tgt):
            # Retry once with completely bare prompt and stricter budget.
            bare_prompt = self._apply_chat_template(self.build_prompt(source, src, tgt, None, context_history=None))
            bare_cfg, _ = self._make_config(source, src, tgt)
            try:
                bare_cfg.max_new_tokens = max(16, int(getattr(bare_cfg, "max_new_tokens", 32) * 0.65))
            except Exception:
                pass
            retry_raw = self._run_single(bare_prompt, bare_cfg)
            retry_clean = self.clean_output(retry_raw or "", source)
            if retry_clean and not self._is_hallucinated(source, retry_clean, src, tgt):
                cleaned = retry_clean
            else:
                cleaned = ""

        self.calls += 1
        self.total_ms += (time.perf_counter() - t0) * 1000.0
        if not cleaned:
            self.empty_outputs += 1
            return ""
        self.total_chars_out += len(cleaned)
        return cleaned

    def _run_single(self, prompt: str, config: Any) -> str | None:
        try:
            if self._hf_tok is not None and self._ov is not None:
                import numpy as np

                ids = self._hf_tok.encode(prompt, add_special_tokens=False)
                inp = self._ov.Tensor(np.array([ids], dtype=np.int64))
                with self._lock:
                    result = self._pipe.generate(inp, config)
                out_ids = list(result.tokens[0]) if hasattr(result, "tokens") else list(result)
                return self._hf_tok.decode(out_ids, skip_special_tokens=True)
            with self._lock:
                result = self._pipe.generate(prompt, config)
            return self._extract_text(result)
        except Exception as exc:
            self.failures += 1
            self.load_error = f"generate failed: {exc}"
            return None

    def translate_batch(
        self,
        items: Sequence[tuple[str, str | None, str | None, Sequence[str] | None]],
        *,
        context_history: Sequence[tuple[str, str]] | None = None,
    ) -> list[str]:
        """XMX GPU_HW_MATMUL left-padded batched translation for Intel Arc GPU / CPU."""
        if not items:
            return []
        if len(items) == 1 or not self.available or self._hf_tok is None or self._ov is None:
            return [
                self.translate(t, s, tg, glossary_hints=gh, context_history=context_history)
                for (t, s, tg, gh) in items
            ]

        import numpy as np

        id_lists: list[list[int]] = []
        sources: list[str] = []
        langs: list[tuple[str, str]] = []
        max_source_len = 16
        for text, src_lang, tgt_lang, gh in items:
            src_text = (text or "").strip()
            sources.append(src_text)
            max_source_len = max(max_source_len, len(src_text))
            s = src_lang or detect_lang(src_text)
            t = tgt_lang or ("en" if s == "zh" else "zh")
            langs.append((s, t))
            prompt = self._apply_chat_template(
                self.build_prompt(src_text, s, t, gh, context_history=None)
            )
            id_lists.append(self._hf_tok.encode(prompt, add_special_tokens=False))

        pad_id = self._hf_tok.pad_token_id
        if pad_id is None:
            pad_id = self._hf_tok.eos_token_id if self._hf_tok.eos_token_id is not None else 0
        max_len = max(len(x) for x in id_lists)
        padded = np.full((len(id_lists), max_len), int(pad_id), dtype=np.int64)
        attn = np.zeros((len(id_lists), max_len), dtype=np.int64)
        for i, ids in enumerate(id_lists):
            padded[i, max_len - len(ids) :] = ids
            attn[i, max_len - len(ids) :] = 1

        # Pick generous direction for batch max_new_tokens, then guard each item individually
        batch_tgt = "en" if any(t == "en" for _, t in langs) else "zh"
        config, _ = self._make_config("x" * max_source_len, "zh" if batch_tgt == "en" else "en", batch_tgt)
        t0 = time.perf_counter()
        try:
            enc = self._genai.TokenizedInputs(self._ov.Tensor(padded), self._ov.Tensor(attn))
            with self._lock:
                res = self._pipe.generate(enc, config)
            dt_ms = (time.perf_counter() - t0) * 1000.0
            outputs: list[str] = []
            for i, tok_seq in enumerate(res.tokens):
                raw = self._hf_tok.decode(list(tok_seq), skip_special_tokens=True)
                cleaned = self.clean_output(raw, sources[i])
                s_lang, t_lang = langs[i]
                if cleaned and self._is_hallucinated(sources[i], cleaned, s_lang, t_lang):
                    cleaned = self.translate(sources[i], s_lang, t_lang)
                outputs.append(cleaned)
                self.total_chars_out += len(cleaned)
            self.calls += len(items)
            self.total_ms += dt_ms
            return outputs
        except Exception as exc:
            self.load_error = f"batch fallback: {exc}"
            return [
                self.translate(t, s, tg, glossary_hints=gh, context_history=context_history)
                for (t, s, tg, gh) in items
            ]

    def warmup(self) -> dict[str, Any]:
        """Force graph compile so the first live caption is not stalled."""
        info: dict[str, Any] = {"device": self.device, "available": self.available}
        if not self.available:
            info["error"] = self.load_error
            return info
        t0 = time.perf_counter()
        self.translate("你好，这是一次预热。", "zh", "en")
        info["warmup_ms"] = round((time.perf_counter() - t0) * 1000.0, 2)
        info["load_error"] = self.load_error
        return info

    def stats(self) -> dict[str, Any]:
        return self.model_info()
