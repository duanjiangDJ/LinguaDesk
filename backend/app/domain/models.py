from datetime import datetime, timezone
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, StringConstraints, model_validator


Language = Literal["zh", "en"]
SpeakerState = Literal["confirmed", "pending", "overflow"]
TextState = Literal["draft", "stable", "confirmed", "edited"]
LockState = Literal["auto", "human_confirmed", "human_edited"]
CandidateSource = Literal["model_refined", "tm_fuzzy", "glossary_update"]
TranslationSource = Literal["tm_exact", "tm_fuzzy", "model", "stub"]
KnowledgeKind = Literal["hotwords", "glossary", "tm"]
Nonempty = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]
ShortIdentifier = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=128)]
Confidence = Annotated[float, Field(ge=0, le=1)]


def utc_now() -> datetime:
    return datetime.now(timezone.utc)


class Request(BaseModel):
    model_config = ConfigDict(extra="forbid")


class CreateSessionRequest(Request):
    title: Nonempty = "Meeting"
    max_speakers: int = Field(default=8, ge=1, le=64)


class Session(BaseModel):
    id: str
    title: str
    max_speakers: int
    status: Literal["active"] = "active"
    created_at: datetime = Field(default_factory=utc_now)


class Speaker(BaseModel):
    id: str
    session_id: str
    label: str
    display_name: str
    state: SpeakerState
    utterance_count: int = Field(ge=0)
    avg_confidence: Confidence
    color: str


class PendingCandidate(BaseModel):
    id: str
    translated_text: str
    source: CandidateSource
    created_at: datetime = Field(default_factory=utc_now)


class Segment(BaseModel):
    id: str
    session_id: str
    seq: int = Field(ge=1)
    start_ms: int = Field(ge=0)
    end_ms: int = Field(ge=0)
    speaker_id: str
    speaker_name: str
    speaker_state: SpeakerState
    speaker_confidence: Confidence
    source_lang: Language
    target_lang: Language
    source_text: str
    translated_text: str
    text_state: TextState = "draft"
    lock_state: LockState = "auto"
    pending_candidate: PendingCandidate | None = None
    translation_source: TranslationSource
    latency_ms: float = Field(default=0, ge=0)
    glossary_hits: list[str] = Field(default_factory=list)
    hotword_hits: list[str] = Field(default_factory=list)
    version: int = Field(default=1, ge=1)
    updated_at: datetime = Field(default_factory=utc_now)


class HotwordRequest(Request):
    phrase: Nonempty
    boost: float = Field(default=2.0, gt=0, allow_inf_nan=False)
    lang: Literal["auto", "zh", "en"] = "auto"


class HotwordEntry(HotwordRequest):
    id: str
    origin: str = "human"
    created_at: datetime = Field(default_factory=utc_now)


class GlossaryRequest(Request):
    source_term: Nonempty
    target_term: Nonempty
    source_lang: Language = "zh"
    target_lang: Language = "en"
    case_sensitive: bool = False

    @model_validator(mode="after")
    def validate_direction(self):
        if self.source_lang == self.target_lang:
            raise ValueError("source_lang and target_lang must differ")
        return self


class GlossaryEntry(GlossaryRequest):
    id: str
    origin: str = "human"
    created_at: datetime = Field(default_factory=utc_now)


class TmRequest(Request):
    source_text: Nonempty
    target_text: Nonempty
    source_lang: Language = "zh"
    target_lang: Language = "en"
    origin: str = "human"

    @model_validator(mode="after")
    def validate_direction(self):
        if self.source_lang == self.target_lang:
            raise ValueError("source_lang and target_lang must differ")
        return self


class TmEntry(TmRequest):
    id: str
    hit_count: int = Field(default=0, ge=0)
    created_at: datetime = Field(default_factory=utc_now)


class RevisionRecord(BaseModel):
    model_config = ConfigDict(frozen=True)

    id: str
    session_id: str
    segment_id: str
    field: str
    old_value: str
    new_value: str
    speaker_id: str | None = None
    source_lang: Language | None = None
    target_lang: Language | None = None
    promoted_to: str | None = None
    created_at: datetime = Field(default_factory=utc_now)
    speaker_confidence: Confidence | None = None
    original_source_text: str | None = None
    original_translated_text: str | None = None


class EditSegmentRequest(Request):
    source_text: Nonempty | None = None
    translated_text: Nonempty | None = None
    speaker_id: Nonempty | None = None
    confirm: bool = False
    version: int | None = Field(default=None, ge=1)

    @model_validator(mode="after")
    def require_change(self):
        if all(value is None for value in (self.source_text, self.translated_text, self.speaker_id)) and not self.confirm:
            raise ValueError("Supply a source, translation, speaker, or confirmation")
        return self


class CandidateActionRequest(Request):
    action: Literal["accept", "reject"]
    candidate_id: Nonempty | None = None


class RenameSpeakerRequest(Request):
    display_name: Nonempty


class PromoteCorrectionRequest(Request):
    session_id: Nonempty
    segment_id: Nonempty
    hotword: Nonempty | None = None
    glossary_source: Nonempty | None = None
    glossary_target: Nonempty | None = None
    add_to_tm: bool = False
    source_lang: Language | None = None
    target_lang: Language | None = None

    @model_validator(mode="after")
    def require_destination(self):
        if (self.glossary_source is None) != (self.glossary_target is None):
            raise ValueError("Both glossary terms are required")
        if not (self.hotword or self.glossary_source or self.add_to_tm):
            raise ValueError("Choose at least one promotion destination")
        if self.source_lang is not None and self.source_lang == self.target_lang:
            raise ValueError("source_lang and target_lang must differ")
        return self


class SessionSnapshot(BaseModel):
    session: Session
    speakers: list[Speaker]
    segments: list[Segment]


class EditSegmentResponse(BaseModel):
    segment: Segment
    retranslated_spans: list[int] = Field(default_factory=list)
    total_spans: int = 0
    revision: RevisionRecord | None = None
    speaker_updates: list[Speaker] = Field(default_factory=list, exclude=True)


class PromotionResponse(BaseModel):
    status: Literal["ok"] = "ok"
    promoted: list[KnowledgeKind]


class BenchmarkSummary(BaseModel):
    model_config = ConfigDict(extra="allow")

    generated_at: datetime | None = None
    stages: list[dict] = Field(default_factory=list)


class Ping(Request):
    type: Literal["ping"]


class TextUtterance(Request):
    type: Literal["text_utterance"]
    text: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=16_000)]
    lang: Language
    speaker_hint: ShortIdentifier | None = None


class TriggerModelRefinement(Request):
    type: Literal["trigger_model_refinement"]
    segment_id: ShortIdentifier


class AudioEnd(Request):
    type: Literal["audio_end"]


WebSocketCommand = Annotated[Ping | TextUtterance | TriggerModelRefinement | AudioEnd, Field(discriminator="type")]
