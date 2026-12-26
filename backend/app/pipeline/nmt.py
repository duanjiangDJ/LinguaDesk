"""Bidirectional ZH<->EN NMT: glossary sentinels, TM cache, incremental retranslation.

Native tier: Helsinki-NLP Opus-MT converted to CTranslate2 INT8
  ``models/nmt/opus-mt-zh-en-ct2-int8/`` / ``models/nmt/opus-mt-en-zh-ct2-int8/``
  (``compute_type="int8"``, ``intra_threads=4``, ``inter_threads=1``,
   tokenizer loaded with ``local_files_only=True``).
Degraded tier: deterministic offline lexicon MT (``EngineKind.STUB``).

Backwards compatible: ``GlossaryEnforcer``, ``TranslationMemoryCache``,
``IncrementalRetranslator``, ``BidirectionalNmtEngine``, ``OfflineLexiconMt``.
"""
from __future__ import annotations

import difflib
import os
import re
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Iterable, Sequence

from .contracts import (
    EngineKind,
    ModelFingerprint,
    MtOutput,
    TranslationSource,
    cjk_ratio,
    detect_lang,
    stable_hash,
)

__all__ = [
    "GlossaryEnforcer",
    "TranslationMemoryCache",
    "TmHit",
    "IncrementalRetranslator",
    "BidirectionalNmtEngine",
    "OfflineLexiconMt",
]

_REPO_ROOT = Path(__file__).resolve().parents[3]


# ===========================================================================
# Glossary
# ===========================================================================
_SENTINEL_RE = re.compile(r"<T(\d+)>")
_SENTINEL_SPLIT_RE = re.compile(r"<\s*T\s*(\d+)\s*>")


@dataclass(slots=True)
class GlossaryEntry:
    src: str
    tgt: str
    src_lang: str = "zh"
    case_sensitive: bool = False
    do_not_translate: bool = False
    priority: int = 0


@dataclass(slots=True)
class Placeholder:
    token: str
    src: str
    tgt: str


class GlossaryEnforcer:
    """<T0>/<T1> sentinel protection with monotonicity verification + fallback."""

    def __init__(self, entries: Iterable[dict | GlossaryEntry] | None = None) -> None:
        self._entries: list[GlossaryEntry] = []
        for e in entries or ():
            self.add(e)

    def add(self, entry: dict | GlossaryEntry) -> None:
        if isinstance(entry, GlossaryEntry):
            ge = entry
        else:
            ge = GlossaryEntry(
                src=str(entry.get("src", "")).strip(),
                tgt=str(entry.get("tgt", "")).strip(),
                src_lang=str(entry.get("src_lang", "zh")),
                case_sensitive=bool(entry.get("case_sensitive", False)),
                do_not_translate=bool(entry.get("do_not_translate", False)),
                priority=int(entry.get("priority", 0)),
            )
        if ge.src and ge.tgt:
            self._entries.append(ge)
            self._entries.sort(key=lambda e: (-len(e.src), -e.priority))

    def set(self, entries: Iterable[dict | GlossaryEntry]) -> None:
        self._entries = []
        for e in entries:
            self.add(e)

    @property
    def entries(self) -> list[GlossaryEntry]:
        return list(self._entries)

    @property
    def version(self) -> str:
        return stable_hash(tuple(sorted((e.src, e.tgt) for e in self._entries)), size=12)

    def protect(self, text: str, src_lang: str) -> tuple[str, list[Placeholder]]:
        holders: list[Placeholder] = []
        out = text
        for e in self._entries:
            if e.src_lang != src_lang:
                continue
            hay = out if e.case_sensitive else out.lower()
            needle = e.src if e.case_sensitive else e.src.lower()
            pos = hay.find(needle)
            while pos >= 0:
                tok = f"<T{len(holders)}>"
                holders.append(Placeholder(tok, e.src, e.tgt))
                out = out[:pos] + tok + out[pos + len(e.src):]
                hay = out if e.case_sensitive else out.lower()
                pos = hay.find(needle, pos + len(tok))
        return out, holders

    def restore(self, text: str, holders: Sequence[Placeholder]) -> tuple[str, list[str], float]:
        if not holders:
            return text, [], 1.0
        text = repair_sentinels(text)
        found = _SENTINEL_RE.findall(text)
        order_ok = all(int(a) < int(b) for a, b in zip(found, found[1:])) if len(found) > 1 else True
        out = text
        hits: list[str] = []
        for ph in holders:
            if ph.token in out:
                out = out.replace(ph.token, ph.tgt)
                hits.append(ph.src)
        if _SENTINEL_RE.search(out):
            out = _SENTINEL_RE.sub("", out)
        for ph in holders:
            if ph.token not in text:
                if not order_ok or ph.src not in hits:
                    if ph.src.lower() not in out.lower() and ph.tgt.lower() not in out.lower():
                        out = f"{out} ({ph.tgt})"
        compliance = len(hits) / max(len(holders), 1)
        return re.sub(r"\s{2,}", " ", out).strip(), hits, round(compliance, 4)


def repair_sentinels(text: str) -> str:
    """Collapse sentence-piece-mangled sentinels back to ``<Tn>``.

    Marian/Opus-MT shreds ``<T0>`` into ``< T 0 >`` (4 tokens). Without this the
    glossary restore path silently degrades to the parenthetical fallback.
    """
    if not text:
        return text
    repaired = _SENTINEL_SPLIT_RE.sub(lambda m: f"<T{m.group(1)}>", text)
    return repaired


# ===========================================================================
# Translation memory
# ===========================================================================
@dataclass(slots=True)
class TmHit:
    text: str
    score: float
    exact: bool
    origin: str = "human"
    src: str = ""

    @property
    def source(self) -> TranslationSource:
        return TranslationSource.TM_EXACT if self.exact else TranslationSource.TM_FUZZY


class TranslationMemoryCache:
    """Exact O(1) + fuzzy lookups isolated by (model_fp, glossary_ver, langs)."""

    def __init__(self, model_fp: str = "lexicon", glossary_ver: str = "0", *,
                 fuzzy_threshold: float = 0.85, max_entries: int = 50_000) -> None:
        self.model_fp = model_fp
        self.glossary_ver = glossary_ver
        self.fuzzy_threshold = float(fuzzy_threshold)
        self.max_entries = int(max_entries)
        self._exact: dict[str, dict[str, Any]] = {}
        self._tokens: dict[str, set[str]] = {}
        self.lookups = 0
        self.exact_hits = 0
        self.fuzzy_hits = 0
        self.puts = 0

    @staticmethod
    def _norm(text: str) -> str:
        t = text.strip().lower()
        t = re.sub(r"[\s\u3000]+", " ", t)
        return re.sub(r"[，。！？；：、,.!?;:]+$", "", t)

    def _key(self, src: str, src_lang: str, tgt_lang: str) -> str:
        return stable_hash(self.model_fp, self.glossary_ver, src_lang, tgt_lang, self._norm(src), size=24)

    @staticmethod
    def _tokset(text: str) -> set[str]:
        t = text.lower()
        if cjk_ratio(t) > 0.3:
            return set(ch for ch in t if not ch.isspace())
        return set(re.findall(r"[a-z0-9']+", t))

    def set_fingerprint(self, model_fp: str, glossary_ver: str) -> None:
        if (model_fp, glossary_ver) != (self.model_fp, self.glossary_ver):
            self.model_fp, self.glossary_ver = model_fp, glossary_ver
            self._exact.clear()
            self._tokens.clear()

    def invalidate(self) -> None:
        self._exact.clear()
        self._tokens.clear()

    def put(self, src: str, tgt_text: str, src_lang: str, tgt_lang: str, *, origin: str = "human") -> None:
        if not src.strip() or not tgt_text.strip():
            return
        k = self._key(src, src_lang, tgt_lang)
        self._exact[k] = {"text": tgt_text, "origin": origin, "src": src}
        self._tokens[k] = self._tokset(src)
        self.puts += 1
        if len(self._exact) > self.max_entries:
            self._exact.clear()
            self._tokens.clear()

    def lookup(self, src: str, src_lang: str, tgt_lang: str) -> TmHit | None:
        self.lookups += 1
        k = self._key(src, src_lang, tgt_lang)
        hit = self._exact.get(k)
        if hit is not None:
            self.exact_hits += 1
            return TmHit(hit["text"], 1.0, True, hit["origin"], hit["src"])
        if not self._exact:
            return None
        want = self._tokset(src)
        if len(want) < 2:
            return None
        best: tuple[float, str, str] | None = None
        for k2, toks in self._tokens.items():
            if abs(len(toks) - len(want)) > max(2, int(0.4 * len(want))):
                continue
            inter = len(want & toks)
            if inter == 0:
                continue
            jac = inter / len(want | toks)
            if jac < 0.55:
                continue
            entry = self._exact[k2]
            seq = difflib.SequenceMatcher(None, self._norm(src), self._norm(entry["src"])).ratio()
            score = 0.5 * jac + 0.5 * seq
            if best is None or score > best[0]:
                best = (score, entry["text"], entry["src"])
        if best is not None and best[0] >= self.fuzzy_threshold:
            self.fuzzy_hits += 1
            return TmHit(best[1], round(best[0], 4), False, "human", best[2])
        return None

    def stats(self) -> dict[str, Any]:
        return {"size": len(self._exact), "lookups": self.lookups,
                "exact_hits": self.exact_hits, "fuzzy_hits": self.fuzzy_hits,
                "hit_rate": round((self.exact_hits + self.fuzzy_hits) / max(self.lookups, 1), 4),
                "model_fp": self.model_fp, "glossary_ver": self.glossary_ver}


# ===========================================================================
# Incremental re-translation
# ===========================================================================
_ZH_SPAN_RE = re.compile(r"[^，。；！？,;!?]+[，。；！？,;!?]?")
_EN_SPAN_RE = re.compile(r"[^,;.!?]+[,;.!?]?")


@dataclass(slots=True)
class IncrementalResult:
    text: str
    retranslated_indices: list[int]
    total_spans: int
    spans: list[str] = field(default_factory=list)

    @property
    def dirty_ratio(self) -> float:
        return len(self.retranslated_indices) / max(self.total_spans, 1)


class IncrementalRetranslator:
    """Hash-diff spans; only dirty spans hit the translator."""

    def __init__(self, *, max_span_chars: int = 120) -> None:
        self.max_span_chars = int(max_span_chars)
        self._cache: dict[str, str] = {}
        self.total_translated = 0
        self.total_skipped = 0

    def reset(self) -> None:
        self._cache.clear()

    def split_spans(self, text: str, lang: str) -> list[str]:
        pattern = _ZH_SPAN_RE if lang == "zh" else _EN_SPAN_RE
        raw = [m.group(0).strip() for m in pattern.finditer(text or "")]
        spans: list[str] = []
        for s in raw:
            if not s:
                continue
            if len(s) > self.max_span_chars:
                cut = max(1, len(s) // 2)
                spans.extend([s[:cut], s[cut:]])
            else:
                spans.append(s)
        return spans or ([text] if text.strip() else [])

    def translate(self, text: str, src_lang: str, tgt_lang: str,
                  translate_fn: Callable[[str], str]) -> IncrementalResult:
        spans = self.split_spans(text, src_lang)
        dirty: list[int] = []
        out: list[str] = []
        for i, span in enumerate(spans):
            key = stable_hash(self._signature(span), tgt_lang, size=20)
            cached = self._cache.get(key)
            if cached is None:
                val = translate_fn(span)
                self._cache[key] = val
                dirty.append(i)
                self.total_translated += 1
            else:
                val = cached
                self.total_skipped += 1
            out.append(val)
        return IncrementalResult(_join_spans(out, tgt_lang), dirty, len(spans), spans)

    @staticmethod
    def _signature(span: str) -> str:
        return re.sub(r"[\s\u3000]+", "", span).lower()

    def stats(self) -> dict[str, Any]:
        return {"cached_spans": len(self._cache), "translated": self.total_translated,
                "skipped": self.total_skipped}


def _join_spans(spans: Sequence[str], lang: str) -> str:
    if lang == "zh":
        return "".join(spans)
    return " ".join(s.strip() for s in spans if s.strip())


# ===========================================================================
# Offline lexicon MT (degraded tier)
# ===========================================================================
_ZH_EN_PHRASES = """
你好|Hello
您好|Hello
大家好|Hello everyone
早上好|Good morning
下午好|Good afternoon
谢谢|Thank you
谢谢你|Thank you
多谢|Thanks a lot
不客气|You are welcome
对不起|Sorry
没关系|It's fine
再见|Goodbye
我们开始吧|Let's get started
我们开始今天的会议|Let's start today's meeting
先同步一下项目进度|let's sync up on the project status
上周的部署已经全部完成|the deployment was fully completed last week
线上延迟降低了百分之三十|online latency dropped by thirty percent
我们需要确认一下排期|we need to confirm the schedule
这个版本什么时候可以上线|when can this version go live
模型量化的效果比预期好|quantization worked better than expected
推理速度提升了大概两倍|inference is roughly twice as fast
客户反馈语音识别的准确率还不够稳定|customers report that recognition accuracy is not stable enough
特别是专有名词|especially proper nouns
我建议先做一轮小范围测试|I suggest a limited pilot first
再决定是否全量发布|before deciding on a full release
这个需求的风险点在哪里|what are the risk points of this requirement
我们的架构分成三层|our architecture has three layers
音频、识别、翻译|audio, recognition and translation
说话人区分的准确率需要再优化|speaker diarization accuracy needs more work
尤其是换人的时候|especially when the speaker changes
翻译记忆命中可以节省大量时间|translation memory hits save a lot of time
请把术语表更新到最新的版本|please update the glossary to the latest version
包括所有人名和产品名|including all people and product names
今天的结论是先把延迟压到八百毫秒以内|the conclusion today is to keep latency under eight hundred milliseconds
我们需要更多时间|we need more time
我们需要更多资源|we need more resources
我们需要一个明确的方案|we need a clear plan
我没有问题|I have no questions
我同意|I agree
我不同意|I disagree
这很重要|this is important
这是下一步|this is the next step
我们下周再讨论|we will discuss it next week
我们明天继续|we will continue tomorrow
请确认一下|please confirm
请再检查一遍|please check again
完成了|is done
已经完成了|has been completed
正在进行|is in progress
还没有开始|has not started yet
没有问题了|no more questions
风险很高|the risk is high
风险可控|the risk is under control
成本太高|the cost is too high
预算不够|the budget is not enough
时间不够|there is not enough time
效果很好|the result is good
性能没问题|performance is fine
延迟太高|the latency is too high
准确率不够|the accuracy is not enough
数据不完整|the data is incomplete
测试通过了|the test passed
上线成功了|the rollout succeeded
出问题了|something went wrong
需要回滚|a rollback is needed
需要重新评估|a re-evaluation is needed
下一步做什么|what is the next step
谁来负责|who is responsible
什么时候完成|when will it be done
为什么这么慢|why is it so slow
怎么做|how should we do it
在哪里部署|where do we deploy
用户反馈很好|user feedback is good
客户很满意|the customer is satisfied
这是一个好主意|that is a good idea
我们再看看|let's look again
我们保持一致|let's stay aligned
我明白了|I understand
我确认一下|let me confirm
我记录一下|let me note it down
我们尽快开始|let's start as soon as possible
"""

_ZH_EN_WORDS = """
我|I
我们|we
你们|you
他们|they
她|she
他|he
它|it
的|'s
和|and
与|and
或|or
但是|but
因为|because
所以|so
如果|if
然后|then
现在|now
今天|today
明天|tomorrow
下周|next week
上周|last week
这个|this
那个|that
这些|these
那些|those
会议|meeting
项目|project
需求|requirement
方案|plan
问题|problem
风险|risk
进度|progress
排期|schedule
版本|version
发布|release
上线|go live
部署|deployment
测试|test
模型|model
数据|data
架构|architecture
性能|performance
延迟|latency
准确率|accuracy
速度|speed
成本|cost
预算|budget
资源|resources
团队|team
客户|customer
用户|user
产品|product
术语表|glossary
翻译记忆|translation memory
热词|hotwords
说话人|speaker
语音识别|speech recognition
翻译|translation
量化|quantization
推理|inference
服务器|server
接口|interface
文档|document
结论|conclusion
建议|suggestion
优先级|priority
下一步|next step
时间|time
地点|place
原因|reason
结果|result
已经|already
正在|currently
需要|need
可以|can
应该|should
必须|must
会|will
能|can
做|do
完成|complete
开始|start
继续|continue
确认|confirm
讨论|discuss
决定|decide
检查|check
更新|update
优化|optimize
降低|reduce
提升|improve
增加|increase
减少|decrease
解决|solve
支持|support
使用|use
实现|implement
设计|design
开发|develop
评估|evaluate
负责|be responsible for
很|very
比较|relatively
非常|very
好|good
高|high
低|low
大|big
小|small
多|more
少|less
快|fast
慢|slow
新的|new
旧的|old
"""

_EN_ZH_PHRASES = """
good morning|早上好
good afternoon|下午好
hello everyone|大家好
thank you|谢谢
thanks a lot|多谢
you are welcome|不客气
let's get started|我们开始吧
let's start today's meeting|我们开始今天的会议
let's sync up on the project status|先同步一下项目进度
the deployment was fully completed last week|上周的部署已经全部完成
online latency dropped by thirty percent|线上延迟降低了百分之三十
we need to confirm the schedule|我们需要确认一下排期
when can this version go live|这个版本什么时候可以上线
quantization worked better than expected|模型量化的效果比预期好
inference is roughly twice as fast|推理速度提升了大概两倍
i suggest a limited pilot first|我建议先做一轮小范围测试
before deciding on a full release|再决定是否全量发布
what are the risks|风险点在哪里
our architecture has three layers|我们的架构分成三层
translation memory hits save a lot of time|翻译记忆命中可以节省大量时间
please update the glossary|请更新术语表
inference latency|推理延迟
speaker diarization|说话人区分
speech recognition|语音识别
end to end latency|端到端延迟
as soon as possible|尽快
next week|下周
last week|上周
go live|上线
roll back|回滚
run the tests|运行测试
check again|再检查一遍
good idea|好主意
i agree|我同意
i disagree|我不同意
i have no questions|我没有问题
no more questions|没有问题了
in progress|正在进行
has been completed|已经完成了
not enough time|时间不够
too expensive|成本太高
"""

_EN_ZH_WORDS = """
i|我
we|我们
you|你
they|他们
he|他
she|她
it|它
the|
a|
an|
and|和
or|或者
but|但是
because|因为
so|所以
if|如果
then|然后
now|现在
today|今天
tomorrow|明天
this|这个
that|那个
these|这些
those|那些
meeting|会议
project|项目
requirement|需求
plan|方案
problem|问题
issue|问题
risk|风险
progress|进度
schedule|排期
version|版本
release|发布
deployment|部署
test|测试
model|模型
data|数据
architecture|架构
performance|性能
latency|延迟
accuracy|准确率
speed|速度
cost|成本
budget|预算
resources|资源
team|团队
customer|客户
user|用户
product|产品
glossary|术语表
speaker|说话人
translation|翻译
quantization|量化
inference|推理
server|服务器
interface|接口
document|文档
conclusion|结论
suggestion|建议
priority|优先级
time|时间
result|结果
need|需要
needs|需要
can|可以
should|应该
must|必须
will|会
is|是
are|是
was|是
were|是
be|是
do|做
does|做
did|做
done|完成
complete|完成
completed|完成了
start|开始
started|开始了
continue|继续
confirm|确认
discuss|讨论
decide|决定
check|检查
update|更新
optimize|优化
reduce|降低
improve|提升
increase|增加
decrease|减少
solve|解决
support|支持
use|使用
implement|实现
design|设计
develop|开发
evaluate|评估
very|非常
good|好
better|更好
best|最好
high|高
low|低
big|大
small|小
more|更多
less|更少
fast|快
slow|慢
new|新的
old|旧的
not|不
no|没有
yes|是的
please|请
again|再一次
all|所有
every|每个
some|一些
more time|更多时间
next|下一个
last|上一个
next week|下周
"""


def _parse_table(block: str) -> dict[str, str]:
    table: dict[str, str] = {}
    for line in block.strip().splitlines():
        line = line.strip()
        if not line or "|" not in line:
            continue
        src, _, tgt = line.partition("|")
        src = src.strip()
        if src:
            table[src.lower() if src.isascii() else src] = tgt.strip()
    return table


class OfflineLexiconMt:
    """Deterministic, weight-free ZH<->EN lexicon translator (STUB tier)."""

    name = "offline-lexicon-mt"
    kind = EngineKind.STUB
    fingerprint = ModelFingerprint(model_id="offline-lexicon-mt", quant="n/a", license="repo")

    def __init__(self) -> None:
        self.zh_en_phrases = _parse_table(_ZH_EN_PHRASES)
        self.zh_en_words = _parse_table(_ZH_EN_WORDS)
        self.en_zh_phrases = _parse_table(_EN_ZH_PHRASES)
        self.en_zh_words = _parse_table(_EN_ZH_WORDS)
        self._zh_phr_sorted = sorted(self.zh_en_phrases, key=len, reverse=True)
        self._en_phr_sorted = sorted(self.en_zh_phrases, key=len, reverse=True)

    def translate(self, text: str, src_lang: str, tgt_lang: str) -> str:
        t = (text or "").strip()
        if not t:
            return ""
        if tgt_lang == "zh" or (tgt_lang is None and cjk_ratio(t) < 0.3):
            return self._en_to_zh(t)
        return self._zh_to_en(t)

    def _zh_to_en(self, text: str) -> str:
        clauses = re.split(r"([，。；！？、])", text)
        out: list[str] = []
        buf = ""
        for part in clauses:
            if part in "，。；！？、":
                if buf.strip():
                    out.append(self._zh_clause(buf.strip(), punct=part))
                buf = ""
            else:
                buf += part
        if buf.strip():
            out.append(self._zh_clause(buf.strip()))
        s = " ".join(x for x in out if x).strip()
        s = re.sub(r"\s+([,.!?;])", r"\1", s)
        s = re.sub(r"\s{2,}", " ", s)
        if s and s[0].isalpha():
            s = s[0].upper() + s[1:]
        if s and s[-1] not in ".!?":
            s += "."
        return s

    def _zh_clause(self, clause: str, punct: str = "") -> str:
        punct_en = {"，": ",", "。": ".", "；": ";", "！": "!", "？": "?", "、": ","}.get(punct, "")
        table = self.zh_en_phrases
        key = clause.lower() if clause.isascii() else clause
        if key in table:
            return table[key] + punct_en
        for ph in self._zh_phr_sorted:
            if len(ph) >= 3 and clause.startswith(ph):
                rest = clause[len(ph):].strip()
                tail = self._zh_tokens(rest) if rest else ""
                return (table[ph] + (" " + tail if tail else "")).strip() + punct_en
        if clause.endswith("吗") or clause.endswith("？") or clause.endswith("?"):
            body = self._zh_tokens(clause.rstrip("吗？?"))
            return f"{body}?" if body else "?"
        if clause.startswith("不") or clause.startswith("没有") or clause.startswith("没"):
            body = self._zh_tokens(clause[1:] if clause.startswith("不") else clause.lstrip("没有没"))
            return f"do not {body}".strip() + punct_en
        tokens = self._zh_tokens(clause)
        if not tokens:
            return ""
        return tokens + punct_en

    def _zh_tokens(self, clause: str) -> str:
        out: list[str] = []
        i, n = 0, len(clause)
        while i < n:
            ch = clause[i]
            if ch.isspace() or not ("\u4e00" <= ch <= "\u9fff"):
                j = i
                while j < n and not ("\u4e00" <= clause[j] <= "\u9fff"):
                    j += 1
                out.append(clause[i:j].strip())
                i = max(j, i + 1)
                continue
            matched = None
            for ph in self._zh_phr_sorted:
                if clause.startswith(ph, i):
                    matched = (ph, self.zh_en_phrases[ph])
                    break
            if matched is None:
                for L in range(min(6, n - i), 0, -1):
                    cand = clause[i: i + L]
                    if cand in self.zh_en_words:
                        matched = (cand, self.zh_en_words[cand])
                        break
            if matched is None:
                out.append(clause[i])
                i += 1
            else:
                out.append(matched[1])
                i += len(matched[0])
        return " ".join(x for x in (s.strip() for s in out) if x)

    def _en_to_zh(self, text: str) -> str:
        low = text.strip().lower().rstrip(".!?")
        if low in self.en_zh_phrases:
            return self.en_zh_phrases[low] + ("？" if text.strip().endswith("?") else "。")
        for ph in self._en_phr_sorted:
            if len(ph.split()) >= 3 and low.startswith(ph):
                rest = low[len(ph):].strip()
                tail = self._en_tokens(rest) if rest else ""
                return self.en_zh_phrases[ph] + tail + "。"
        body = self._en_tokens(low)
        if not body:
            return ""
        if text.strip().endswith("?"):
            return body + "？"
        return body + "。"

    def _en_tokens(self, text: str) -> str:
        words = re.findall(r"[a-z0-9']+", text.lower())
        out: list[str] = []
        i = 0
        while i < len(words):
            matched = False
            for span in range(min(5, len(words) - i), 0, -1):
                chunk = " ".join(words[i: i + span])
                if chunk in self.en_zh_phrases:
                    out.append(self.en_zh_phrases[chunk])
                    i += span
                    matched = True
                    break
            if matched:
                continue
            w = words[i]
            if w in self.en_zh_words:
                out.append(self.en_zh_words[w])
            elif w.isdigit():
                out.append(w)
            i += 1
        return "".join(x for x in out if x)


# ===========================================================================
# CTranslate2 Opus-MT INT8 (native tier)
# ===========================================================================
_SPECIAL_TOKENS = {"<pad>", "</s>", "<s>", "<unk>", "<mask>", "▁</s>", "▁<pad>"}
_LANG_PREFIX_RE = re.compile(r"^>>[^<]*<<$")


class _Ct2Directional:
    """One direction of Opus-MT: CT2 INT8 model + local-only tokenizer."""

    def __init__(self, model_dir: str | os.PathLike[str], *, compute_type: str = "int8",
                 threads: int = 4, inter_threads: int = 1) -> None:
        self.model_dir = Path(model_dir)
        self.compute_type = compute_type
        self.threads = int(threads)
        self.inter_threads = int(inter_threads)
        self.load_error = ""
        self._tr: Any = None
        self._tok: Any = None
        self._lock = threading.Lock()
        self._load()

    def _load(self) -> None:
        if not (self.model_dir / "model.bin").is_file():
            self.load_error = f"model.bin missing in {self.model_dir}"
            return
        try:
            import ctranslate2  # type: ignore
        except Exception as exc:                       # pragma: no cover
            self.load_error = f"ctranslate2 unavailable: {exc}"
            return
        try:
            self._tr = ctranslate2.Translator(
                str(self.model_dir),
                device="cpu",
                compute_type=self.compute_type,
                intra_threads=self.threads,
                inter_threads=self.inter_threads,
            )
        except Exception as exc:                       # pragma: no cover
            self.load_error = f"Translator init failed: {exc}"
            return
        try:
            from transformers import AutoTokenizer  # type: ignore

            self._tok = AutoTokenizer.from_pretrained(str(self.model_dir), local_files_only=True)
        except Exception as exc:                       # pragma: no cover
            self.load_error = f"tokenizer load failed: {exc}"
            self._tr = None

    @property
    def available(self) -> bool:
        return self._tr is not None and self._tok is not None

    # -- encoding ---------------------------------------------------------
    def _tokenize_variants(self, text: str) -> list[list[str]]:
        """Marian + CT2 has shifted across transformers versions; stay tolerant."""
        tok = self._tok
        variants: list[list[str]] = []
        try:
            ids = tok.encode(text)
            raw = list(tok.convert_ids_to_tokens(ids))
        except Exception:
            return []
        variants.append(list(raw))
        stripped = [t for t in raw if t not in _SPECIAL_TOKENS]
        if stripped and stripped != raw:
            variants.append(stripped)
        no_lang = [t for t in stripped if not _LANG_PREFIX_RE.match(t)]
        if no_lang and no_lang != stripped and no_lang != raw:
            variants.append(no_lang)
        unique: list[list[str]] = []
        seen: set[tuple[str, ...]] = set()
        for v in variants:
            key = tuple(v)
            if v and key not in seen:
                seen.add(key)
                unique.append(v)
        return unique

    def _target_prefix_tokens(self, prefix_text: str) -> list[str]:
        try:
            ids = self._tok.encode(prefix_text)
            toks = list(self._tok.convert_ids_to_tokens(ids))
        except Exception:
            return []
        return [t for t in toks if t not in _SPECIAL_TOKENS and not _LANG_PREFIX_RE.match(t)]

    # -- decoding ---------------------------------------------------------
    def _detokenize(self, hypothesis: Sequence[str]) -> str:
        toks = [
            t for t in hypothesis
            if t not in _SPECIAL_TOKENS and not _LANG_PREFIX_RE.match(t)
        ]
        text = ""
        if toks:
            try:
                text = self._tok.convert_tokens_to_string(list(toks))
            except Exception:
                text = " ".join(toks)
        text = text.replace("▁", " ").replace("Ġ", " ")
        text = re.sub(r"<\s*T\s*(\d+)\s*>", r"<T\1>", text)
        # Remove spurious SentencePiece spaces between Chinese characters & Chinese punctuation
        text = re.sub(r"(?<=[\u4e00-\u9fff，。！？；：、])\s+(?=[\u4e00-\u9fff，。！？；：、])", "", text)
        return re.sub(r"\s{2,}", " ", text).strip()

    # -- inference --------------------------------------------------------
    def translate(self, text: str, *, beam_size: int = 1, target_prefix: str | None = None,
                  max_decoding_length: int = 256) -> str:
        if not self.available or not text.strip():
            return ""
        prefix_tokens = self._target_prefix_tokens(target_prefix) if target_prefix else []
        for tokens in self._tokenize_variants(text):
            kwargs: dict[str, Any] = {
                "beam_size": max(1, int(beam_size)),
                "max_decoding_length": int(max_decoding_length),
            }
            if prefix_tokens:
                kwargs["target_prefix"] = [prefix_tokens]
            try:
                with self._lock:
                    results = self._tr.translate_batch([tokens], **kwargs)
            except Exception:
                if "target_prefix" in kwargs:
                    kwargs.pop("target_prefix", None)
                    try:
                        with self._lock:
                            results = self._tr.translate_batch([tokens], **kwargs)
                    except Exception:
                        continue
                else:
                    continue
            if not results or not results[0].hypotheses:
                continue
            out = self._detokenize(results[0].hypotheses[0])
            if out:
                return out
        return ""


_CT2_CACHE: dict[tuple[str, str, int], _Ct2Directional] = {}
_CT2_LOCK = threading.Lock()
_HYMT_CACHE: dict[str, Any] = {}
_HYMT_LOCK = threading.Lock()


def _get_ov_translator(
    model_dir: Path,
    rel_candidates: Sequence[str],
    *,
    explicit_path: Path | None = None,
    device_preference: tuple[str, ...] = ("GPU", "CPU"),
) -> Any:
    cand = None
    try:
        from .nmt_hymt import HyMtOpenVinoTranslator

        if explicit_path is not None and HyMtOpenVinoTranslator._looks_like_ov_ir(explicit_path):
            cand = explicit_path
        else:
            for rel in rel_candidates:
                p = model_dir / rel
                if HyMtOpenVinoTranslator._looks_like_ov_ir(p):
                    cand = p
                    break
        if cand is None:
            return None
        key = f"{cand.resolve()}:{','.join(device_preference)}"
        with _HYMT_LOCK:
            cached = _HYMT_CACHE.get(key)
            if cached is not None:
                return cached
            engine = HyMtOpenVinoTranslator(model_dir=cand, device_preference=device_preference)
            if engine.available:
                _HYMT_CACHE[key] = engine
                return engine
    except Exception:
        pass
    return None


def _get_mlx_translator(
    model_dir: Path,
    rel_candidates: Sequence[str],
    *,
    explicit_path: Path | None = None,
) -> Any:
    cand = None
    try:
        from .nmt_mlx import MlxLlmTranslator

        if explicit_path is not None and MlxLlmTranslator._looks_like_mlx_lm(explicit_path):
            cand = explicit_path
        else:
            for rel in rel_candidates:
                p = model_dir / rel
                if MlxLlmTranslator._looks_like_mlx_lm(p):
                    cand = p
                    break
        if cand is None:
            return None
        key = f"mlx:{cand.resolve()}"
        with _HYMT_LOCK:
            cached = _HYMT_CACHE.get(key)
            if cached is not None:
                return cached
            engine = MlxLlmTranslator(model_dir=cand)
            if engine.available:
                _HYMT_CACHE[key] = engine
                return engine
    except Exception:
        pass
    return None


def _get_hymt(
    model_dir: Path,
    *,
    explicit_path: Path | None = None,
    device_preference: tuple[str, ...] = ("GPU", "CPU"),
) -> Any:
    ov = _get_ov_translator(
        model_dir,
        (
            "nmt/hy-mt1.5-7b-int4-ov",
            "hy-mt1.5-7b-int4-ov",
            "nmt/hy-mt1.5-1.8b-int4-ov",
            "hy-mt1.5-1.8b-int4-ov",
        ),
        explicit_path=explicit_path,
        device_preference=device_preference,
    )
    if ov is not None:
        return ov
    return _get_mlx_translator(
        model_dir,
        (
            "nmt/hy-mt1.5-7b-4bit-mlx",
            "hy-mt1.5-7b-4bit-mlx",
            "nmt/hy-mt1.5-1.8b-4bit-mlx",
            "hy-mt1.5-1.8b-4bit-mlx",
            "nmt/hy-mt1.5-1.8b-mlx",
        ),
        explicit_path=explicit_path,
    )


def _get_qwen3_nmt(
    model_dir: Path,
    *,
    explicit_path: Path | None = None,
    device_preference: tuple[str, ...] = ("GPU", "CPU"),
) -> Any:
    ov = _get_ov_translator(
        model_dir,
        (
            "nmt/qwen3-8b-int4-ov",
            "qwen3-8b-int4-ov",
        ),
        explicit_path=explicit_path,
        device_preference=device_preference,
    )
    if ov is not None:
        return ov
    return _get_mlx_translator(
        model_dir,
        (
            "nmt/qwen3-8b-4bit-mlx",
            "qwen3-8b-4bit-mlx",
            "nmt/qwen3-8b-mlx",
        ),
        explicit_path=explicit_path,
    )


def _get_ct2(model_dir: Path, *, compute_type: str, threads: int) -> _Ct2Directional:
    key = (str(model_dir), compute_type, int(threads))
    with _CT2_LOCK:
        cached = _CT2_CACHE.get(key)
        if cached is not None:
            return cached
        engine = _Ct2Directional(model_dir, compute_type=compute_type, threads=threads)
        _CT2_CACHE[key] = engine
        return engine


# ===========================================================================
# Engine
# ===========================================================================
class BidirectionalNmtEngine:
    """TM -> glossary protect -> translate -> glossary restore -> TM store."""

    _DRAFT_BEAM = 1
    _STABLE_BEAM = 4

    def __init__(
        self,
        model_dir: str | os.PathLike[str] | None = None,
        *,
        model_id: str = "opus-mt-ct2-int8",
        threads: int = 4,
        enable_tm: bool = True,
        enable_glossary: bool = True,
        enable_incremental: bool = True,
        allow_stub: bool = True,
        glossary: Iterable[dict | GlossaryEntry] | None = None,
        compute_type: str = "int8",
        prefer_native: bool = True,
        nmt_backend: str = "auto",
        enable_hymt: bool = True,
        enable_qwen3_nmt: bool = True,
        hymt_path: str | os.PathLike[str] | None = None,
        qwen3_nmt_path: str | os.PathLike[str] | None = None,
        device_preference: tuple[str, ...] = ("GPU", "CPU"),
    ) -> None:
        self.model_dir = Path(model_dir) if model_dir else _REPO_ROOT / "models"
        self.model_id = model_id
        self.threads = int(threads)
        self.compute_type = compute_type
        self.allow_stub = bool(allow_stub)
        self.enable_tm = bool(enable_tm)
        self.enable_glossary = bool(enable_glossary)
        self.enable_incremental = bool(enable_incremental)
        self.prefer_native = bool(prefer_native)
        self.nmt_backend = (nmt_backend or "auto").lower()
        self.enable_hymt = bool(enable_hymt)
        self.enable_qwen3_nmt = bool(enable_qwen3_nmt)
        self._hymt_path = Path(hymt_path) if hymt_path else None
        self._qwen3_nmt_path = Path(qwen3_nmt_path) if qwen3_nmt_path else None
        self._device_preference = tuple(device_preference)
        self.glossary = GlossaryEnforcer(glossary)
        self.lexicon = OfflineLexiconMt()
        self.fingerprint = self.lexicon.fingerprint
        self.kind = EngineKind.STUB
        self.name = self.lexicon.name
        self.load_error = ""
        self._native: dict[str, _Ct2Directional] = {}
        self._hymt: Any = None
        self._qwen3_nmt: Any = None
        self.native_fallbacks = 0
        if self.prefer_native:
            self._load_native()
        self.tm = TranslationMemoryCache(model_fp=self.fingerprint.short, glossary_ver=self.glossary.version)
        self.incremental = IncrementalRetranslator()
        self.calls = 0

    # -- native -----------------------------------------------------------
    def _direction_candidates(self, direction: str) -> list[Path]:
        root = self.model_dir
        src, _, tgt = direction.partition("-")
        names = [
            f"opus-mt-{direction}-ct2-int8",
            f"opus-mt-{direction}-ct2",
            f"opus-mt-{direction}",
            f"opus-mt-{src}-{tgt}-int8",
            direction,
        ]
        out: list[Path] = []
        for name in names:
            out.append(root / "nmt" / name)
            out.append(root / name)
        if root.is_dir():
            for pattern in (f"**/opus-mt-{direction}*", f"**/*{direction}*ct2*"):
                try:
                    out.extend(sorted(p for p in root.glob(pattern) if p.is_dir()))
                except OSError:
                    pass
        seen: set[Path] = set()
        unique: list[Path] = []
        for p in out:
            if p in seen:
                continue
            seen.add(p)
            if (p / "model.bin").is_file():
                unique.append(p)
        return unique

    def _load_native(self) -> None:
        for direction in ("zh-en", "en-zh"):
            for candidate in self._direction_candidates(direction):
                engine = _get_ct2(candidate, compute_type=self.compute_type, threads=self.threads)
                if engine.available:
                    self._native[direction] = engine
                    break
                self.load_error = engine.load_error
        if self.nmt_backend in ("auto", "hymt"):
            if self.enable_hymt:
                self._hymt = _get_hymt(
                    self.model_dir,
                    explicit_path=self._hymt_path,
                    device_preference=self._device_preference,
                )
            if self.enable_qwen3_nmt:
                self._qwen3_nmt = _get_qwen3_nmt(
                    self.model_dir,
                    explicit_path=self._qwen3_nmt_path,
                    device_preference=self._device_preference,
                )
        if not self._native and self._hymt is None and self._qwen3_nmt is None:
            self.load_error = self.load_error or "no CTranslate2 Opus-MT or OpenVINO LLM model found; using lexicon stub"
            self.fingerprint = self.lexicon.fingerprint
            return
        self.kind = EngineKind.NATIVE
        primary_llm = self._qwen3_nmt or self._hymt
        if self._hymt is not None and self._qwen3_nmt is not None:
            self.name = f"tri-tier(opus+{self._hymt.engine}+{self._qwen3_nmt.engine})"
            self.fingerprint = ModelFingerprint(
                model_id="tri-opus-hymt1.8b-qwen3-8b",
                revision="int8+int4",
                quant="int4",
                path=str(self._qwen3_nmt.model_dir),
                license="Apache-2.0+Tencent-HY-MT",
            )
        elif primary_llm is not None and self.nmt_backend == "hymt":
            self.name = primary_llm.engine
            self.fingerprint = ModelFingerprint(
                model_id=primary_llm.name,
                revision="int4-ov",
                quant="int4",
                path=str(primary_llm.model_dir),
                license="Tencent-HY-MT",
            )
        elif primary_llm is not None and self._native:
            self.name = f"dual-tier(opus-ct2-int8+{primary_llm.engine})"
            self.fingerprint = ModelFingerprint(
                model_id=f"dual-opus-{primary_llm.name}",
                revision="int8+int4",
                quant="int4",
                path=str(primary_llm.model_dir),
                license="CC-BY-4.0+OpenVINO",
            )
        else:
            self.name = f"{self.model_id}"
            first = next(iter(self._native.values()))
            self.fingerprint = ModelFingerprint(
                model_id=self.model_id,
                revision="opus-mt-2020",
                quant=self.compute_type,
                path=str(first.model_dir),
                license="CC-BY-4.0",
            )

    @property
    def native(self) -> bool:
        return bool(self._native)

    @property
    def engine_tier(self) -> str:
        return "L2_native" if self._native else "L0_offline_stub"

    def model_info(self) -> dict[str, Any]:
        return {
            "engine": self.name,
            "kind": self.kind.value,
            "compute_type": self.compute_type,
            "intra_threads": self.threads,
            "directions": {d: str(e.model_dir) for d, e in self._native.items()},
            "fingerprint": self.fingerprint.short,
            "native_fallbacks": self.native_fallbacks,
            "load_error": self.load_error,
        }

    # -- config -----------------------------------------------------------
    def update_glossary(self, entries: Iterable[dict | GlossaryEntry]) -> str:
        self.glossary.set(entries)
        self.tm.set_fingerprint(self.fingerprint.short, self.glossary.version)
        return self.glossary.version

    def update_tm(self, entries: Iterable[dict[str, Any]]) -> int:
        n = 0
        for e in entries:
            self.tm.put(str(e.get("source_text", e.get("src", ""))),
                        str(e.get("translated_text", e.get("tgt", ""))),
                        str(e.get("source_lang", "zh")), str(e.get("target_lang", "en")),
                        origin=str(e.get("origin", "human")))
            n += 1
        return n

    # -- translate --------------------------------------------------------
    def translate(
        self,
        src: str,
        *,
        src_lang: str | None = None,
        tgt_lang: str | None = None,
        use_tm: bool | None = None,
        use_glossary: bool | None = None,
        beam_size: int | None = None,
        cache_result: bool = True,
        context_history: Sequence[tuple[str, str]] | None = None,
    ) -> MtOutput:
        t0 = time.perf_counter()
        self.calls += 1
        text = (src or "").strip()
        src_lang = src_lang or detect_lang(text)
        tgt_lang = tgt_lang or ("en" if src_lang == "zh" else "zh")
        use_tm = self.enable_tm if use_tm is None else use_tm
        use_glossary = self.enable_glossary if use_glossary is None else use_glossary
        beam = self._DRAFT_BEAM if beam_size is None else max(1, int(beam_size))
        if not text:
            return MtOutput("", src_lang, tgt_lang, TranslationSource.MODEL, 0.0,
                            engine=self.name, kind=self.kind)

        tm_hit = self.tm.lookup(text, src_lang, tgt_lang) if use_tm else None
        if tm_hit is not None and tm_hit.exact:
            return MtOutput(
                text=tm_hit.text, src_lang=src_lang, tgt_lang=tgt_lang,
                source=TranslationSource.TM_EXACT,
                latency_ms=(time.perf_counter() - t0) * 1000.0,
                cached=True, tm_score=1.0, engine=self.name, kind=self.kind,
            )

        masked, holders = self.glossary.protect(text, src_lang) if use_glossary else (text, [])
        # Only reuse a fuzzy TM hit verbatim when it is human-curated and nearly identical in length;
        # never let a short partial draft truncate a longer final utterance.
        use_fuzzy = (
            tm_hit is not None
            and not tm_hit.exact
            and tm_hit.origin == "human"
            and tm_hit.score >= 0.92
            and len(tm_hit.source) >= 0.9 * len(text)
        )

        if use_fuzzy and tm_hit is not None:
            draft = tm_hit.text
            source = TranslationSource.TM_FUZZY
            kind, engine = EngineKind.NATIVE if self.native else EngineKind.STUB, "tm-fuzzy"
        else:
            draft, source, kind, engine = self._mt(
                masked, src_lang, tgt_lang, beam=beam, context_history=context_history
            )

        final, hits, compliance = self.glossary.restore(draft, holders)
        latency = (time.perf_counter() - t0) * 1000.0
        max_cache_len = max(48, int(len(text) * (1.8 if tgt_lang == "zh" else 5.5)) + 24)
        if use_tm and cache_result and final.strip() and len(final) <= max_cache_len:
            self.tm.put(text, final, src_lang, tgt_lang, origin="model")
        return MtOutput(
            text=final, src_lang=src_lang, tgt_lang=tgt_lang, source=source, latency_ms=latency,
            glossary_hits=hits, compliance=compliance, cached=bool(use_fuzzy),
            tm_score=tm_hit.score if use_fuzzy and tm_hit else 0.0, engine=engine, kind=kind,
        )

    def _mt(self, text: str, src_lang: str, tgt_lang: str, *, beam: int = 1,
            context_history: Sequence[tuple[str, str]] | None = None
            ) -> tuple[str, TranslationSource, EngineKind, str]:
        # Specialist 3-tier routing (empirically calibrated on Intel Arc 140T 16GB GPU):
        #   1) Drafts (beam < 4): Opus-MT CTranslate2 INT8 (CPU, ~35ms)
        #   2) Stable ZH->EN & short/simple EN->ZH (<= 7 words): HY-MT1.5-1.8B INT4 (Arc GPU, ~300-520ms)
        #      -> 5-8x faster on ZH->EN with zero Chinese proper-noun hallucination
        #   3) Complex / idiomatic / multi-clause EN->ZH (> 7 words): Qwen3-8B INT4 (Arc GPU, /no_think)
        #      -> studio-grade English->Chinese conditionals, idioms, and numbers!
        want_llm = (self._hymt is not None or self._qwen3_nmt is not None) and (
            self.nmt_backend == "hymt" or (self.nmt_backend == "auto" and beam >= self._STABLE_BEAM)
        )
        if want_llm:
            en_words = text.split()
            low_txt = text.lower()
            is_complex_en = (
                len(en_words) >= 12
                or any(
                    kw in low_txt
                    for kw in (
                        " would ", " could ", " should ", " might ", "if i ", "if we ",
                        "unless ", "although ", "whereas ", "even though", "rather than",
                        "million", "billion", "trillion", "thousand",
                    )
                )
            )
            use_qwen3 = (
                self._qwen3_nmt is not None
                and src_lang == "en"
                and tgt_lang == "zh"
                and (is_complex_en or self._hymt is None)
            )
            chosen = self._qwen3_nmt if use_qwen3 else (self._hymt or self._qwen3_nmt)
            if chosen is not None:
                out = chosen.translate(text, src_lang=src_lang, tgt_lang=tgt_lang, context_history=context_history)
                if out:
                    return out, TranslationSource.MODEL, EngineKind.NATIVE, chosen.engine
                # Fallback to secondary GPU LLM before Opus-MT
                alt = self._hymt if chosen is self._qwen3_nmt else self._qwen3_nmt
                if alt is not None:
                    out = alt.translate(text, src_lang=src_lang, tgt_lang=tgt_lang, context_history=None)
                    if out:
                        return out, TranslationSource.MODEL, EngineKind.NATIVE, alt.engine
                self.native_fallbacks += 1
        direction = f"{src_lang}-{tgt_lang}"
        native = self._native.get(direction)
        if native is not None:
            out = native.translate(text, beam_size=beam)
            if out:
                return out, TranslationSource.MODEL, EngineKind.NATIVE, self.name
            self.native_fallbacks += 1
        out = self.lexicon.translate(text, src_lang, tgt_lang)
        return out, TranslationSource.STUB, EngineKind.STUB, self.lexicon.name

    # -- incremental ------------------------------------------------------
    def translate_incremental(
        self, text: str, *, src_lang: str | None = None, tgt_lang: str | None = None
    ) -> tuple[str, list[int], int]:
        src_lang = src_lang or detect_lang(text)
        tgt_lang = tgt_lang or ("en" if src_lang == "zh" else "zh")
        res = self.incremental.translate(
            text, src_lang, tgt_lang,
            lambda span: self.translate(span, src_lang=src_lang, tgt_lang=tgt_lang,
                                        beam_size=self._DRAFT_BEAM).text,
        )
        return res.text, res.retranslated_indices, res.total_spans

    def reset_incremental(self) -> None:
        self.incremental.reset()

    # -- introspection ----------------------------------------------------
    def metrics(self) -> dict[str, Any]:
        return {
            "engine": self.name,
            "kind": self.kind.value,
            "fingerprint": self.fingerprint.short,
            "glossary_entries": len(self.glossary.entries),
            "glossary_ver": self.glossary.version,
            "native": self.native,
            "load_error": self.load_error,
            "tm": self.tm.stats(),
            "incremental": self.incremental.stats(),
            "calls": self.calls,
        }
