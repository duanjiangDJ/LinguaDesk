"""Apple Silicon MLX 4-bit LLM translator (HY-MT1.5-1.8B & Qwen3-8B on Metal GPU).

Models:
  * ``models/nmt/hy-mt1.5-1.8b-4bit-mlx/`` (``mlx-community/HY-MT1.5-1.8B-4bit``)
  * ``models/nmt/qwen3-8b-4bit-mlx/``      (``mlx-community/Qwen3-8B-4bit``)

Executed through ``mlx_lm.load`` / ``mlx_lm.generate`` on Apple Silicon Metal GPU.
Shares prompt templates, English large-number conversion hints, hallucination
guards, and output cleanup with :mod:`backend.app.pipeline.nmt_hymt` so macOS
Apple Silicon hosts produce the same translation quality and routing behavior
as Intel Arc GPU hosts.
"""
from __future__ import annotations

import threading
import time
from pathlib import Path
from typing import Any, Iterable, Sequence

from .contracts import detect_lang
from .nmt_hymt import (
    HYMT_INSTRUCTION_TEMPLATES,
    HyMtOpenVinoTranslator,
    _extract_en_number_hints,
)

__all__ = ["MlxLlmTranslator"]

_REPO_ROOT = Path(__file__).resolve().parents[3]
_LANG_NAMES = {"zh": "Chinese", "en": "English"}


class MlxLlmTranslator:
    """Apple Silicon MLX 4-bit bidirectional translator (Metal GPU)."""

    name = "hy-mt1.5-1.8b-4bit-mlx"
    quant = "4bit"

    def __init__(
        self,
        model_dir: str | Path | None = None,
        *,
        max_new_tokens_cap: int = 256,
        min_new_tokens: int = 48,
        repetition_penalty: float = 1.02,
        use_chat_template: bool = True,
        warmup: bool = False,
        enable_glossary_in_prompt: bool = True,
    ) -> None:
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
        self._mlx_lm: Any = None
        self._model: Any = None
        self._tokenizer: Any = None
        self._sampler: Any = None
        self._logits_processors: Any = None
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
    def _looks_like_mlx_lm(path: Path) -> bool:
        if not path.is_dir():
            return False
        # Exclude OpenVINO IR directories.
        if (path / "openvino_model.xml").is_file():
            return False
        if not (path / "config.json").is_file():
            return False
        if (
            (path / "model.safetensors").is_file()
            or (path / "model.safetensors.index.json").is_file()
            or (path / "weights.npz").is_file()
        ):
            return True
        try:
            return any(path.glob("*.safetensors"))
        except OSError:
            return False

    @classmethod
    def _resolve_model(cls, model_dir: str | Path | None) -> Path | None:
        if model_dir:
            path = Path(model_dir)
            if cls._looks_like_mlx_lm(path):
                return path
            if path.is_dir():
                for child in sorted(p for p in path.iterdir() if p.is_dir()):
                    if cls._looks_like_mlx_lm(child):
                        return child
            return None
        root = _REPO_ROOT / "models"
        for rel in (
            "nmt/qwen3-8b-4bit-mlx",
            "nmt/hy-mt1.5-1.8b-4bit-mlx",
            "nmt/hy-mt1.5-1.8b-mlx",
            "nmt/qwen3-8b-mlx",
        ):
            cand = root / rel
            if cls._looks_like_mlx_lm(cand):
                return cand
        return None

    # -- build ------------------------------------------------------------
    def _build(self) -> None:
        try:
            import mlx_lm  # type: ignore
        except Exception as exc:
            self.load_error = f"mlx_lm unavailable: {exc}"
            return

        try:
            model, tokenizer = mlx_lm.load(str(self.model_dir))
        except Exception as exc:
            self.load_error = f"mlx_lm load failed: {exc}"
            return

        sampler = None
        logits_processors = None
        try:
            from mlx_lm.sample_utils import make_logits_processors, make_sampler  # type: ignore

            sampler = make_sampler(temp=0.0)
            if self.repetition_penalty > 1.0:
                logits_processors = make_logits_processors(repetition_penalty=self.repetition_penalty)
        except Exception:
            pass

        self._mlx_lm = mlx_lm
        self._model = model
        self._tokenizer = tokenizer
        self._sampler = sampler
        self._logits_processors = logits_processors
        self.device = "Metal"
        self.engine = f"{self.name}@Metal"
        self.load_error = ""

    # -- properties -------------------------------------------------------
    @property
    def available(self) -> bool:
        return self._model is not None and self._tokenizer is not None and self._mlx_lm is not None

    def model_info(self) -> dict[str, Any]:
        return {
            "engine": self.engine or self.name,
            "available": self.available,
            "model_dir": str(self.model_dir or ""),
            "device": self.device,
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
        _ = context_history
        header = f"{head} {' '.join(extra_rules)}".strip() if extra_rules else head
        return f"{header}{sep}{body}".format(text=text.strip())

    def _apply_chat_template(self, prompt: str) -> str:
        if not self.use_chat_template or self._tokenizer is None:
            return prompt
        apply = getattr(self._tokenizer, "apply_chat_template", None)
        if not callable(apply):
            return prompt
        history = [{"role": "user", "content": prompt}]
        if self.is_qwen3:
            try:
                rendered = apply(history, tokenize=False, add_generation_prompt=True, enable_thinking=False)
                if isinstance(rendered, str) and rendered.strip():
                    return rendered
            except Exception:
                pass
        try:
            rendered = apply(history, tokenize=False, add_generation_prompt=True)
            if isinstance(rendered, str) and rendered.strip():
                return rendered
        except Exception:
            pass
        return prompt

    def _token_budget(self, text: str, tgt_lang: str) -> int:
        if tgt_lang == "zh":
            est = max(24, int(len(text) * 0.9) + 20)
        else:
            est = max(28, int(len(text) * 2.2) + 24)
        return min(self.max_new_tokens_cap, est)

    def _run_single(self, prompt: str, max_tokens: int) -> str | None:
        kwargs: dict[str, Any] = {
            "prompt": prompt,
            "max_tokens": int(max_tokens),
            "verbose": False,
        }
        if self._sampler is not None:
            kwargs["sampler"] = self._sampler
        if self._logits_processors is not None:
            kwargs["logits_processors"] = self._logits_processors

        try:
            with self._lock:
                try:
                    out = self._mlx_lm.generate(self._model, self._tokenizer, **kwargs)
                except TypeError:
                    # Compatibility fallback for older mlx-lm signatures.
                    kwargs.pop("logits_processors", None)
                    try:
                        out = self._mlx_lm.generate(self._model, self._tokenizer, **kwargs)
                    except TypeError:
                        kwargs.pop("sampler", None)
                        out = self._mlx_lm.generate(self._model, self._tokenizer, **kwargs)
            return str(out or "")
        except Exception as exc:
            self.failures += 1
            self.load_error = f"mlx_lm generate failed: {exc}"
            return None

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
        budget = self._token_budget(source, tgt)

        t0 = time.perf_counter()
        raw = self._run_single(prompt, budget)
        if raw is None:
            return ""

        cleaned = HyMtOpenVinoTranslator.clean_output(raw, source)
        if cleaned and HyMtOpenVinoTranslator._is_hallucinated(source, cleaned, src, tgt):
            bare_prompt = self._apply_chat_template(self.build_prompt(source, src, tgt, None, context_history=None))
            retry_budget = max(16, int(budget * 0.65))
            retry_raw = self._run_single(bare_prompt, retry_budget)
            retry_clean = HyMtOpenVinoTranslator.clean_output(retry_raw or "", source)
            if retry_clean and not HyMtOpenVinoTranslator._is_hallucinated(source, retry_clean, src, tgt):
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

    def translate_batch(
        self,
        items: Sequence[tuple[str, str | None, str | None, Sequence[str] | None]],
        *,
        context_history: Sequence[tuple[str, str]] | None = None,
    ) -> list[str]:
        return [
            self.translate(t, s, tg, glossary_hints=gh, context_history=context_history)
            for (t, s, tg, gh) in items
        ]

    def warmup(self) -> dict[str, Any]:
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
