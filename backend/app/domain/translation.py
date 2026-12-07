import re
from collections import defaultdict, deque
from collections.abc import Callable
from dataclasses import dataclass, field
from difflib import SequenceMatcher

from .models import GlossaryEntry, HotwordEntry, Language, TmEntry, TranslationSource


Translator = Callable[[str, Language, Language], str]
Alignment = list[tuple[str, str]]
IncrementalRetranslator = Callable[[list[str], Alignment, Callable[[str], str]], tuple[Alignment, list[int]]]
# Keep decimal points and dotted identifiers inside clauses.
_BOUNDARY = re.compile(r"[。！？；，、]+|[!?;,]+|\.(?=\s|$)|\n+")
_WORD = re.compile(r"[A-Za-z][A-Za-z'’-]*")
_DEMO_PAIRS = {
    "大家好": "Hello everyone",
    "今天讨论发布计划": "today we are discussing the release plan",
    "发布计划": "release plan",
    "我们先确认时间表": "Let's confirm the schedule first",
    "好的": "Okay",
    "下午会发会议记录": "The minutes will be sent this afternoon",
    "谢谢": "Thank you",
    "thank you": "谢谢",
    "let's confirm the schedule": "先确认时间表",
    "the release is ready": "发布已准备就绪",
    "i will send the notes": "我会发送会议记录",
    "hello everyone": "大家好",
}


def split_clauses(text: str) -> list[str]:
    clauses = []
    start = 0
    for boundary in _BOUNDARY.finditer(text):
        piece = text[start:boundary.end()].strip()
        if piece:
            clauses.append(piece)
        start = boundary.end()
    remainder = text[start:].strip()
    if remainder:
        clauses.append(remainder)
    return clauses


def join_clauses(texts: list[str], language: Language) -> str:
    return ("" if language == "zh" else " ").join(piece for piece in texts if piece)


def align_translation(source: str, target: str) -> Alignment | None:
    original = split_clauses(source)
    if len(original) == 1:
        return [(original[0], target)]
    translated = split_clauses(target)
    if len(original) == len(translated):
        return list(zip(original, translated, strict=True))
    return None


def fallback_translate(text: str, source_lang: Language, target_lang: Language) -> str:
    content = text.rstrip("。！？；，、.!?;,")
    translation = _DEMO_PAIRS.get(content.casefold())
    if translation is None:
        return text
    punctuation = text[len(content):]
    table = str.maketrans("。！？；，、", ".!?;,,") if target_lang == "en" else str.maketrans(".!?;,", "。！？；，")
    return translation + punctuation.translate(table)


def _one_edit_apart(left: str, right: str) -> bool:
    if len(left) == len(right):
        mismatches = [i for i, (a, b) in enumerate(zip(left, right)) if a != b]
        if len(mismatches) == 1:
            return True
        return (
            len(mismatches) == 2 and mismatches[1] == mismatches[0] + 1
            and left[mismatches[0]] == right[mismatches[1]]
            and right[mismatches[0]] == left[mismatches[1]]
        )
    if abs(len(left) - len(right)) != 1:
        return False
    longer, shorter = (left, right) if len(left) > len(right) else (right, left)
    index = next((i for i, (a, b) in enumerate(zip(longer, shorter)) if a != b), len(shorter))
    return longer[index + 1:] == shorter[index:]


def apply_hotwords(text: str, language: Language, entries: list[HotwordEntry]) -> tuple[str, list[str]]:
    applicable = sorted(
        (entry for entry in entries if entry.lang in ("auto", language)),
        key=lambda item: (-len(item.phrase), -item.boost),
    )
    hits = set()
    for entry in applicable:
        phrase = entry.phrase
        english = bool(phrase.isascii() and any(character.isalpha() for character in phrase))
        escaped = re.escape(phrase)
        pattern = rf"(?<![A-Za-z0-9_]){escaped}(?![A-Za-z0-9_])" if english else escaped
        text, count = re.subn(pattern, lambda _: phrase, text, flags=re.IGNORECASE)
        if count:
            hits.add(phrase)
    exact_words = {word.casefold() for entry in applicable for word in _WORD.findall(entry.phrase)}
    fuzzy_terms = dict.fromkeys(entry.phrase for entry in applicable if len(entry.phrase) >= 5 and _WORD.fullmatch(entry.phrase))

    def correct_word(match):
        word = match[0].casefold()
        if word in exact_words:
            return match[0]
        candidates = [phrase for phrase in fuzzy_terms if _one_edit_apart(word, phrase.casefold())]
        if len(candidates) == 1:
            hits.add(candidates[0])
            return candidates[0]
        return match[0]

    normalized = _WORD.sub(correct_word, text) if fuzzy_terms else text
    return normalized, list(dict.fromkeys(entry.phrase for entry in applicable if entry.phrase in hits))


@dataclass(slots=True)
class Translated:
    text: str
    alignment: Alignment
    source: TranslationSource
    changed: list[int] = field(default_factory=list)
    glossary_hits: list[str] = field(default_factory=list)
    tm_entry: TmEntry | None = None


def _matching_terms(
    terms: list[GlossaryEntry], source_lang: Language, target_lang: Language,
) -> list[tuple[re.Pattern, GlossaryEntry]]:
    patterns = []
    for entry in sorted(terms, key=lambda item: -len(item.source_term)):
        if (entry.source_lang, entry.target_lang) != (source_lang, target_lang):
            continue
        escaped = re.escape(entry.source_term)
        if entry.source_term.isascii():
            escaped = rf"(?<![A-Za-z0-9_]){escaped}(?![A-Za-z0-9_])"
        patterns.append((re.compile(escaped, 0 if entry.case_sensitive else re.IGNORECASE), entry))
    return patterns


def _translate_clause(
    text: str, translator: Translator, source_lang: Language, target_lang: Language,
    patterns: list[tuple[re.Pattern, GlossaryEntry]],
) -> str:
    matches = sorted(
        (match.start(), -len(match[0]), match.end(), entry.target_term)
        for pattern, entry in patterns
        for match in pattern.finditer(text)
    )
    if not matches:
        return translator(text, source_lang, target_lang)

    def translate_gap(gap):
        content = gap.strip()
        if not content:
            return gap
        left = len(gap) - len(gap.lstrip())
        right = len(gap.rstrip())
        return gap[:left] + translator(content, source_lang, target_lang) + gap[right:]

    parts = []
    cursor = 0
    for start, _, end, term in matches:
        if start < cursor:
            continue
        parts.append(translate_gap(text[cursor:start]))
        parts.append(term)
        cursor = end
    parts.append(translate_gap(text[cursor:]))
    return "".join(parts)


def retranslate_clauses(
    clauses: list[str], previous: Alignment, translate_clause: Callable[[str], str],
) -> tuple[Alignment, list[int]]:
    matcher = SequenceMatcher(a=[source for source, _ in previous], b=clauses, autojunk=False)
    matched = {
        block.b + offset: block.a + offset
        for block in matcher.get_matching_blocks()
        for offset in range(block.size)
    }
    used = set(matched.values())
    moved = defaultdict(deque)
    for index, (source, target) in enumerate(previous):
        if index not in used:
            moved[source].append(target)
    alignment = []
    changed = []
    for index, clause in enumerate(clauses):
        if index in matched:
            target = previous[matched[index]][1]
        elif moved[clause]:
            target = moved[clause].popleft()
        else:
            target = translate_clause(clause)
            changed.append(index)
        alignment.append((clause, target))
    return alignment, changed


def translate(
    text: str,
    source_lang: Language,
    target_lang: Language,
    translator: Translator,
    translation_source: TranslationSource,
    terms: list[GlossaryEntry],
    tm: list[TmEntry],
    *,
    previous: Alignment | None = None,
    incremental: IncrementalRetranslator = retranslate_clauses,
) -> Translated:
    clauses = split_clauses(text)
    patterns = _matching_terms(terms, source_lang, target_lang)
    glossary_hits = [entry.source_term for pattern, entry in patterns if pattern.search(text)]
    if previous is None:
        normalized = " ".join(text.casefold().split())
        for entry in tm:
            key = " ".join(entry.source_text.casefold().split())
            if (entry.source_lang, entry.target_lang, key) == (source_lang, target_lang, normalized):
                return Translated(
                    entry.target_text, align_translation(text, entry.target_text) or [(text, entry.target_text)],
                    "tm_exact", glossary_hits=glossary_hits, tm_entry=entry,
                )
        incremental = retranslate_clauses

    def translate_clause(clause):
        return _translate_clause(clause, translator, source_lang, target_lang, patterns)

    alignment, changed = incremental(clauses, previous or [], translate_clause)
    return Translated(
        join_clauses([target for _, target in alignment], target_lang),
        alignment, translation_source, changed, glossary_hits,
    )
