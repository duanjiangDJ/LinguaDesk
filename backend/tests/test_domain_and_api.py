import csv
import io
import json
import sqlite3
import struct
import wave
from contextlib import closing, contextmanager
from datetime import datetime

import numpy as np
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from app.api import ConnectionManager, api_router, ws_router
from app.api import routes
from app.domain.state_machine import Caption, TranslationService
from app.pipeline.asr import TimeFixture
from app.pipeline.orchestrator import PipelineOrchestrator
from app.storage.db import Database


@contextmanager
def translation_app(path=":memory:", **service_options):
    db = Database(path)
    app = FastAPI()
    app.state.service = TranslationService(db, **service_options)
    app.state.manager = ConnectionManager()
    app.include_router(api_router)
    app.include_router(ws_router)
    try:
        with TestClient(app) as client:
            yield client, app.state.service
    finally:
        db.close()


@pytest.fixture
def client():
    with translation_app() as (test_client, _):
        yield test_client


def read_json(response):
    assert response.is_success, response.text
    return response.json()


def create_session(client, **options):
    return read_json(client.post("/api/sessions", json=options))["id"]


def receive_events(socket, command=None):
    if command is not None:
        socket.send_json(command)
    socket.send_json({"type": "ping"})
    events = []
    for _ in range(200):
        event = socket.receive_json()
        if event["type"] == "pong":
            return events
        events.append(event)
    pytest.fail("WebSocket did not acknowledge ping after 200 events")


def segment_events(events):
    return [event["segment"] for event in events if event["type"] == "segment_upsert"]


def stable_segment(events):
    return next(segment for segment in segment_events(events) if segment["text_state"] == "stable")


def send_text(socket, text, lang="zh", speaker="spk_1"):
    return receive_events(socket, {
        "type": "text_utterance",
        "text": text,
        "lang": lang,
        "speaker_hint": speaker,
    })


def inject_text(client, session_id, text, lang="zh", speaker="spk_1"):
    with client.websocket_connect(f"/ws/sessions/{session_id}") as socket:
        assert socket.receive_json()["type"] == "session_state"
        return stable_segment(send_text(socket, text, lang, speaker))


def edit_url(session_id, segment_id):
    return f"/api/sessions/{session_id}/segments/{segment_id}"


def test_rest_and_websocket_share_caption_lifecycle(client):
    health = read_json(client.get("/api/health"))
    assert {"status", "hardware", "models", "engine_tier", "optimizations"} <= health.keys()
    session_id = create_session(client, title="Bilingual review")
    sessions = read_json(client.get("/api/sessions"))
    assert [(session["id"], session["title"]) for session in sessions] == [
        (session_id, "Bilingual review"),
    ]
    with client.websocket_connect(f"/ws/sessions/{session_id}") as socket:
        snapshot = socket.receive_json()
        assert snapshot["type"] == "session_state"
        assert snapshot["session"]["id"] == session_id
        assert snapshot["speakers"] == snapshot["segments"] == []
        assert receive_events(socket) == []

        events = send_text(socket, "会议开始。")
        draft, stable = segment_events(events)
        assert (draft["text_state"], stable["text_state"]) == ("draft", "stable")
        assert draft["id"] == stable["id"]
        assert draft["version"] < stable["version"]
        assert (stable["source_lang"], stable["target_lang"]) == ("zh", "en")
        assert stable["lock_state"] == "auto"
        assert any(event["type"] == "speaker_upsert" for event in events)

        url = edit_url(session_id, stable["id"])
        response = read_json(client.patch(url, json={"confirm": True}))
        confirmed = response["segment"]
        assert (confirmed["text_state"], confirmed["lock_state"]) == ("confirmed", "human_confirmed")
        assert confirmed["translated_text"] == stable["translated_text"]
        assert confirmed["version"] > stable["version"]
        assert segment_events(receive_events(socket)) == [confirmed]
        assert read_json(client.get(f"/api/sessions/{session_id}"))["segments"] == [confirmed]


def test_stable_audio_can_correct_the_draft_speaker_without_counting_two_turns():
    with translation_app() as (client, service):
        session_id = create_session(client)
        draft, = segment_events(service.ingest_caption(session_id, Caption(
            "audio_turn", "先开会。", "zh", "spk_1", 0, 500, "draft", 0.46,
        )))
        stable, = segment_events(service.ingest_caption(session_id, Caption(
            "audio_turn", "现在开会。", "zh", "spk_2", 0, 1_300, "stable", 0.96,
        )))
        assert (draft["id"], stable["id"]) == ("audio_turn", "audio_turn")
        assert (draft["speaker_id"], stable["speaker_id"]) == ("spk_1", "spk_2")
        assert (stable["source_text"], stable["text_state"]) == ("现在开会。", "stable")
        snapshot = read_json(client.get(f"/api/sessions/{session_id}"))
        assert snapshot["segments"] == [stable]
        active = {
            speaker["id"]: speaker["utterance_count"]
            for speaker in snapshot["speakers"]
            if speaker["utterance_count"]
        }
        assert active == {"spk_2": 1}


@pytest.mark.parametrize("human_edit", [False, True], ids=["confirmed", "edited"])
@pytest.mark.parametrize("action", ["accept", "reject"])
def test_model_candidate_requires_explicit_adjudication(human_edit, action):
    with translation_app() as (client, service):
        session_id = create_session(client)
        original = inject_text(client, session_id, "请核对会议纪要。")
        segment_id = original["id"]
        url = edit_url(session_id, segment_id)
        edit = {"translated_text": "Human minutes revision."} if human_edit else {"confirm": True}
        locked = read_json(client.patch(url, json=edit))["segment"]
        expected_lock = "human_edited" if human_edit else "human_confirmed"
        assert locked["lock_state"] == expected_lock
        human_text = locked["translated_text"]

        candidate_segment = service.apply_model_translation(
            session_id, segment_id, "Model minutes revision.", expected_source=original["source_text"],
        )
        persisted = read_json(client.get(f"/api/sessions/{session_id}"))["segments"][0]
        assert candidate_segment.translated_text == persisted["translated_text"] == human_text
        assert persisted["pending_candidate"]["translated_text"] == "Model minutes revision."
        assert persisted["pending_candidate"]["source"] == "model_refined"
        assert persisted["lock_state"] == expected_lock

        result = read_json(client.post(f"{url}/candidate", json={"action": action}))
        assert result["translated_text"] == ("Model minutes revision." if action == "accept" else human_text)
        assert result["pending_candidate"] is None
        assert result["lock_state"] in {"human_edited", "human_confirmed"}
        assert result["version"] > persisted["version"]


def test_websocket_refinement_broadcasts_candidate_and_preserves_human_edit(client):
    session_id = create_session(client)
    with client.websocket_connect(f"/ws/sessions/{session_id}") as socket:
        assert socket.receive_json()["type"] == "session_state"
        segment = stable_segment(send_text(socket, "Please start the meeting.", "en"))
        url = edit_url(session_id, segment["id"])
        human = read_json(client.patch(url, json={"translated_text": "各位，现在开会。"}))["segment"]
        assert segment_events(receive_events(socket)) == [human]

        suggested, = segment_events(receive_events(socket, {
            "type": "trigger_model_refinement", "segment_id": segment["id"],
        }))
        assert suggested["translated_text"] == "各位，现在开会。"
        assert suggested["pending_candidate"]["translated_text"] != "各位，现在开会。"
        assert suggested["lock_state"] == "human_edited"

        retained = read_json(client.post(f"{url}/candidate", json={"action": "reject"}))
        assert (retained["translated_text"], retained["pending_candidate"]) == ("各位，现在开会。", None)
        assert segment_events(receive_events(socket)) == [retained]


def test_obsolete_correction_cannot_displace_a_newer_revision():
    with translation_app() as (client, service):
        session_id = create_session(client)
        initial = inject_text(client, session_id, "Please start the meeting.", "en")
        segment_id = initial["id"]
        url = edit_url(session_id, segment_id)
        corrected = read_json(client.patch(url, json={
            "translated_text": "开会。", "version": initial["version"],
        }))["segment"]
        stale_edit = client.patch(url, json={"translated_text": "旧版", "version": initial["version"]})
        assert stale_edit.status_code == 409
        assert read_json(client.get(f"/api/sessions/{session_id}"))["segments"] == [corrected]

        previous = service.apply_model_translation(session_id, segment_id, "首先开会。")
        current = service.apply_model_translation(session_id, segment_id, "现在开会。")
        stale_choice = client.post(f"{url}/candidate", json={
            "action": "accept", "candidate_id": previous.pending_candidate.id,
        })
        assert stale_choice.status_code == 409
        adopted = read_json(client.post(f"{url}/candidate", json={
            "action": "accept", "candidate_id": current.pending_candidate.id,
        }))
        assert (adopted["translated_text"], adopted["pending_candidate"]) == ("现在开会。", None)


@pytest.mark.parametrize(("human_text", "expected"), [
    pytest.param(None, "First stays. After edit. Last stays.", id="automatic"),
    pytest.param("Human-authored caption.", "First stays. After edit. Last stays.", id="human_locked"),
    pytest.param("Human first. Human middle. Human last.", "Human first. After edit. Human last.",
                 id="preserve_aligned_human_clauses"),
])
def test_source_edit_translates_only_changed_clauses(human_text, expected):
    calls = []
    translations = {
        "首句保留": "First stays.",
        "修改前": "Before edit.",
        "修改后": "After edit.",
        "末句保留": "Last stays.",
    }

    def translator(text, source_lang, target_lang):
        clause = text.strip(" 。.!?\n")
        calls.append((clause, source_lang, target_lang))
        return translations[clause]

    with translation_app(translator=translator) as (client, _):
        session_id = create_session(client)
        original = inject_text(client, session_id, "首句保留。修改前。末句保留。")
        url = edit_url(session_id, original["id"])
        if human_text is not None:
            read_json(client.patch(url, json={"translated_text": human_text}))
        calls.clear()

        result = read_json(client.patch(url, json={"source_text": "首句保留。修改后。末句保留。"}))
        segment = result["segment"]
        assert calls == [("修改后", "zh", "en")]
        assert result["retranslated_spans"] == [1]
        assert result["total_spans"] == 3
        assert result["revision"]["field"] == "source_text"
        assert (result["revision"]["old_value"], result["revision"]["new_value"]) == (
            "首句保留。修改前。末句保留。", "首句保留。修改后。末句保留。",
        )
        if human_text is not None:
            assert segment["translated_text"] == human_text
            assert segment["lock_state"] == "human_edited"
            candidate = segment["pending_candidate"]
            translation = candidate["translated_text"]
            adopted = read_json(client.post(f"{url}/candidate", json={
                "action": "accept", "candidate_id": candidate["id"],
            }))
            assert adopted["translated_text"] == translation
        else:
            assert segment["pending_candidate"] is None
            translation = segment["translated_text"]
        assert translation.split() == expected.split()


def test_simulation_emits_short_interjection_no_pause_switch_and_ninth_speaker(client):
    session_id = create_session(client)
    with client.websocket_connect(f"/ws/sessions/{session_id}") as socket:
        assert socket.receive_json()["session"]["id"] == session_id
        result = read_json(client.post(f"/api/sessions/{session_id}/simulate"))
        events = receive_events(socket)
    stable = [segment for segment in segment_events(events) if segment["text_state"] == "stable"]
    assert result["injected_segments"] == len(stable)
    assert {segment["source_lang"] for segment in stable} == {"zh", "en"}
    assert any(
        first["end_ms"] == second["start_ms"] and first["speaker_id"] != second["speaker_id"]
        for first, second in zip(stable, stable[1:])
    )

    short = next(segment for segment in stable if segment["speaker_state"] == "pending")
    assert short["end_ms"] - short["start_ms"] < 1_000
    warning = next(event for event in events if event["type"] == "speaker_overflow_warning")
    assert (warning["active_count"], warning["max_speakers"]) == (9, 8)
    assert warning["code"] == "speaker_limit_exceeded"
    assert [segment["speaker_id"] for segment in stable if segment["speaker_state"] == "overflow"] == [
        warning["speaker_id"],
    ]

    confirmed = read_json(client.post(f"/api/sessions/{session_id}/speakers/{short['speaker_id']}/confirm"))
    assert confirmed["state"] == "confirmed"
    snapshot = read_json(client.get(f"/api/sessions/{session_id}"))
    assert next(segment for segment in snapshot["segments"] if segment["id"] == short["id"])[
        "speaker_state"
    ] == "confirmed"


class RecordingPipeline:
    def __init__(self):
        self.frames = []
        self.relabels = []

    def process_pcm(self, session_id, pcm, *, sample_format, sample_rate, final):
        self.frames.append((session_id, pcm, sample_format, sample_rate, final))
        return [{
            "type": "metrics_tick", "vad_active": True, "rtf": 0.1, "e2e_ms": 1.0,
            "tm_hit_rate": 0.0, "active_speakers": 1,
        }]

    def relabel_feedback(self, session_id, segment_id, speaker_id):
        self.relabels.append((session_id, segment_id, speaker_id))


def test_speaker_rename_and_relabel_are_session_scoped_and_feed_back():
    pipeline = RecordingPipeline()
    with translation_app(pipeline=pipeline) as (client, _):
        session_id = create_session(client)
        other_session = create_session(client)
        segment = inject_text(client, session_id, "第一位发言。")
        segment_two = inject_text(client, session_id, "Second speaker.", "en", "spk_2")
        other = inject_text(client, other_session, "Different session.", "en")
        speaker_id = segment_two["speaker_id"]
        rename_url = f"/api/sessions/{session_id}/speakers/{speaker_id}/rename"
        renamed = read_json(client.post(rename_url, json={"display_name": "Riley"}))
        assert renamed["display_name"] == "Riley"

        url = edit_url(session_id, segment["id"])
        response = read_json(client.patch(url, json={"speaker_id": speaker_id}))
        assert (response["segment"]["speaker_id"], response["segment"]["speaker_name"]) == (speaker_id, "Riley")
        assert response["revision"]["field"] == "speaker_id"
        assert pipeline.relabels == [(session_id, segment["id"], speaker_id)]

        wrong_session = client.patch(edit_url(other_session, other["id"]), json={"speaker_id": speaker_id})
        assert wrong_session.status_code == 404
        other_snapshot = read_json(client.get(f"/api/sessions/{other_session}"))
        assert other_snapshot["segments"] == [other]


def test_relabel_updates_active_speaker_count_before_overflow(client):
    session_id = create_session(client, max_speakers=2)
    with client.websocket_connect(f"/ws/sessions/{session_id}") as socket:
        assert socket.receive_json()["type"] == "session_state"
        first = stable_segment(send_text(socket, "First.", "en", "spk_1"))
        stable_segment(send_text(socket, "Second.", "en", "spk_2"))

        read_json(client.patch(edit_url(session_id, first["id"]), json={"speaker_id": "spk_2"}))
        roster = [event["speaker"] for event in receive_events(socket) if event["type"] == "speaker_upsert"]
        assert {speaker["id"]: speaker["utterance_count"] for speaker in roster} == {"spk_1": 0, "spk_2": 2}

        events = send_text(socket, "Third.", "en", "spk_3")
        assert stable_segment(events)["speaker_state"] == "confirmed"
        assert all(event["type"] != "speaker_overflow_warning" for event in events)
        events = send_text(socket, "Fourth.", "en", "spk_4")
        warning = next(event for event in events if event["type"] == "speaker_overflow_warning")
        assert (warning["active_count"], warning["max_speakers"]) == (3, 2)


def test_opaque_translation_memory_requires_text_for_an_unaligned_edit(client):
    session_id = create_session(client)
    source = "Start. Middle. End."
    translated = "这就是完整会议纪要。"
    read_json(client.post("/api/knowledge/tm", json={
        "source_text": source, "target_text": translated, "source_lang": "en", "target_lang": "zh",
    }))
    segment = inject_text(client, session_id, source, "en")
    assert (segment["translated_text"], segment["translation_source"]) == (translated, "tm_exact")

    url = edit_url(session_id, segment["id"])
    edit = {"source_text": "Start. Changed. End."}
    rejected = client.patch(url, json=edit)
    assert rejected.status_code == 409
    assert read_json(client.get(f"/api/sessions/{session_id}"))["segments"] == [segment]

    human = "开始。已更正。结束。"
    accepted = read_json(client.patch(url, json={**edit, "translated_text": human}))
    assert (accepted["segment"]["translated_text"], accepted["segment"]["lock_state"]) == (human, "human_edited")
    assert accepted["retranslated_spans"] == []


def test_promoted_hotword_glossary_and_translation_memory_apply_to_new_speech(client):
    session_id = create_session(client)
    original = inject_text(client, session_id, "Rivora will attend.", "en")
    url = edit_url(session_id, original["id"])
    read_json(client.patch(url, json={"translated_text": "里沃拉将出席。"}))
    promotion = read_json(client.post("/api/knowledge/promote", json={
        "session_id": session_id, "segment_id": original["id"],
        "hotword": "Rivora", "glossary_source": "Rivora", "glossary_target": "里沃拉",
        "add_to_tm": True,
    }))
    assert set(promotion["promoted"]) == {"hotwords", "glossary", "tm"}
    hotword, = read_json(client.get("/api/knowledge/hotwords"))
    glossary, = read_json(client.get("/api/knowledge/glossary"))
    memory, = read_json(client.get("/api/knowledge/tm"))
    assert (hotword["phrase"], glossary["source_term"], glossary["target_term"]) == ("Rivora", "Rivora", "里沃拉")
    assert (memory["source_text"], memory["target_text"], memory["origin"]) == (
        "Rivora will attend.", "里沃拉将出席。", "human",
    )

    new_session = create_session(client)
    corrected = inject_text(client, new_session, "Rivorra is ready.", "en")
    assert corrected["source_text"] == "Rivora is ready."
    assert corrected["hotword_hits"] == ["Rivora"]
    assert corrected["glossary_hits"] == ["Rivora"]
    assert "里沃拉" in corrected["translated_text"]
    repeated = inject_text(client, new_session, "Rivora will attend.", "en")
    assert (repeated["translated_text"], repeated["translation_source"]) == ("里沃拉将出席。", "tm_exact")


def test_unconfirmed_promotion_does_not_partially_change_knowledge(client):
    session_id = create_session(client)
    segment = inject_text(client, session_id, "Rivora will attend.", "en")
    rejected = client.post("/api/knowledge/promote", json={
        "session_id": session_id, "segment_id": segment["id"], "hotword": "Rivora",
        "glossary_source": "Rivora", "glossary_target": "里沃拉", "add_to_tm": True,
    })
    assert 400 <= rejected.status_code < 500
    for collection in ("hotwords", "glossary", "tm"):
        assert read_json(client.get(f"/api/knowledge/{collection}")) == []


def test_failed_cache_activation_rolls_back_all_knowledge_and_ledger_writes():
    class KnowledgePipeline:
        should_fail = False

        def refresh_knowledge(self, hotwords, glossary, tm):
            self.entries = (
                [entry.phrase for entry in hotwords],
                [entry.target_term for entry in glossary],
                [entry.target_text for entry in tm],
            )
            if self.should_fail:
                self.should_fail = False
                raise RuntimeError("Fixture rejected knowledge activation")

    pipeline = KnowledgePipeline()
    with translation_app(pipeline=pipeline) as (client, _):
        session_id = create_session(client)
        segment = inject_text(client, session_id, "Rivora will attend.", "en")
        read_json(client.patch(edit_url(session_id, segment["id"]), json={"translated_text": "里沃拉将出席。"}))
        before = read_json(client.get("/api/revisions", params={"session_id": session_id}))
        payload = {
            "session_id": session_id, "segment_id": segment["id"], "hotword": "Rivora",
            "glossary_source": "Rivora", "glossary_target": "里沃拉", "add_to_tm": True,
        }
        pipeline.should_fail = True
        failed = client.post("/api/knowledge/promote", json=payload)
        assert failed.status_code == 503

        assert pipeline.entries == ([], [], [])
        assert read_json(client.get("/api/revisions", params={"session_id": session_id})) == before
        for collection in ("hotwords", "glossary", "tm"):
            assert read_json(client.get(f"/api/knowledge/{collection}")) == []

        read_json(client.post("/api/knowledge/promote", json=payload))
        assert pipeline.entries == (["Rivora"], ["里沃拉"], ["里沃拉将出席。"])


@pytest.mark.parametrize(("collection", "entry", "identity"), [
    ("hotwords", {"phrase": "Rivora", "lang": "en"}, "phrase"),
    ("glossary", {"source_term": "Rivora", "target_term": "里沃拉", "source_lang": "en", "target_lang": "zh"},
     "source_term"),
    ("tm", {"source_text": "Rivora is ready.", "target_text": "里沃拉准备好了。",
            "source_lang": "en", "target_lang": "zh", "origin": "human"}, "source_text"),
])
def test_knowledge_entry_can_be_created_listed_and_deleted(client, collection, entry, identity):
    url = f"/api/knowledge/{collection}"
    created = read_json(client.post(url, json=entry))
    assert created[identity] == entry[identity]
    assert read_json(client.get(url)) == [created]
    assert read_json(client.delete(f"{url}/{created['id']}"))["deleted"] is True
    assert read_json(client.get(url)) == []


def test_revision_ledger_survives_restart_and_exports_jsonl_csv(tmp_path):
    path = tmp_path / "ledger.db"
    with translation_app(path) as (client, _):
        session_id = create_session(client)
        segment = inject_text(client, session_id, "Rivora will attend.", "en")
        segment_id = segment["id"]
        human_text = '里沃拉将出席，备注："已确认"。\n请记录。'
        read_json(client.patch(edit_url(session_id, segment_id), json={
            "source_text": "Rivora will chair the meeting.", "translated_text": human_text,
        }))
        read_json(client.post("/api/knowledge/promote", json={
            "session_id": session_id, "segment_id": segment_id, "hotword": "Rivora", "add_to_tm": True,
        }))

    with closing(sqlite3.connect(path)) as conn:
        assert conn.execute("PRAGMA journal_mode").fetchone() == ("wal",)
        with pytest.raises(sqlite3.IntegrityError, match="revision ledger is immutable"):
            conn.execute("UPDATE revision_ledger SET payload = '{}'")
        with pytest.raises(sqlite3.IntegrityError, match="revision ledger is immutable"):
            conn.execute("DELETE FROM revision_ledger")
        with pytest.raises(sqlite3.IntegrityError, match="revision ledger is immutable"):
            conn.execute(
                "INSERT OR REPLACE INTO revision_ledger(id, session_id, segment_id, payload) "
                "SELECT id, session_id, segment_id, '{}' FROM revision_ledger LIMIT 1"
            )

    with translation_app(path) as (client, _):
        rows = read_json(client.get("/api/revisions", params={"session_id": session_id}))
        by_field = {row["field"]: row for row in rows}
        assert by_field["source_text"]["old_value"] == "Rivora will attend."
        assert by_field["source_text"]["new_value"] == "Rivora will chair the meeting."
        assert by_field["translated_text"]["old_value"] == segment["translated_text"]
        assert by_field["translated_text"]["new_value"] == human_text
        assert any(row["promoted_to"] for row in rows)
        assert len(read_json(client.get("/api/revisions", params={"session_id": session_id, "limit": 1}))) == 1

        required = {
            "id", "session_id", "segment_id", "field", "old_value", "new_value", "speaker_id",
            "source_lang", "target_lang", "promoted_to", "created_at",
            "speaker_confidence", "original_source_text", "original_translated_text",
        }
        for row in rows:
            assert required <= row.keys()
            assert (row["session_id"], row["segment_id"], row["speaker_id"]) == (session_id, segment_id, "spk_1")
            assert (row["source_lang"], row["target_lang"]) == ("en", "zh")
            assert row["speaker_confidence"] == segment["speaker_confidence"]
            assert row["original_source_text"] == "Rivora will attend."
            assert row["original_translated_text"] == segment["translated_text"]
            assert datetime.fromisoformat(row["created_at"]).utcoffset().total_seconds() == 0

        url = "/api/revisions/export"
        jsonl = client.get(url, params={"format": "jsonl", "session_id": session_id})
        assert jsonl.is_success
        assert ".jsonl" in jsonl.headers["content-disposition"]
        jsonl_rows = {row["id"]: row for row in map(json.loads, jsonl.text.splitlines())}
        assert jsonl_rows == {row["id"]: row for row in rows}

        csv_response = client.get(url, params={"format": "csv", "session_id": session_id})
        assert csv_response.is_success
        assert ".csv" in csv_response.headers["content-disposition"]
        csv_rows = {row["id"]: row for row in csv.DictReader(io.StringIO(csv_response.content.decode("utf-8-sig")))}
        assert csv_rows.keys() == jsonl_rows.keys()
        assert csv_rows[by_field["translated_text"]["id"]]["new_value"] == human_text
        assert required <= csv_rows[by_field["source_text"]["id"]].keys()


def test_audio_frames_and_wav_upload_reach_pipeline_with_correct_encoding():
    pipeline = RecordingPipeline()
    pcm = struct.pack("<hhh", -1200, 0, 850)
    floats = struct.pack("<fff", 0.0, 0.25, -0.25)
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as audio:
        audio.setparams((1, 2, 16_000, 0, "NONE", "not compressed"))
        audio.writeframes(pcm)

    with translation_app(pipeline=pipeline) as (client, _):
        session_id = create_session(client)
        url = f"/ws/sessions/{session_id}"
        for query, chunk in (("", pcm), ("?encoding=float32", floats)):
            with client.websocket_connect(url + query) as socket:
                assert socket.receive_json()["type"] == "session_state"
                socket.send_bytes(b"\0")
                malformed, = receive_events(socket)
                assert (malformed["type"], malformed["message"]) == ("error", "Invalid PCM frame")
                socket.send_bytes(chunk)
                metrics, = receive_events(socket)
                assert (metrics["type"], metrics["vad_active"]) == ("metrics_tick", True)

        upload = read_json(client.post(f"/api/sessions/{session_id}/audio-file", files={
            "file": ("meeting.wav", buffer.getvalue(), "audio/wav"),
        }))
        assert upload["processed_bytes"] == len(pcm)
        observed = [frame[:4] for frame in pipeline.frames if frame[1]]
        assert observed == [
            (session_id, pcm, "int16", 16_000), (session_id, floats, "float32", 16_000),
            (session_id, pcm, "int16", 16_000),
        ]


def test_real_pcm_pipeline_updates_one_caption_from_draft_to_stable(tmp_path):
    source = "Please confirm the schedule."

    class FixtureOrchestrator(PipelineOrchestrator):
        def create_session(self, *args, **kwargs):
            runtime = super().create_session(*args, **kwargs)
            runtime.asr.set_time_fixtures([TimeFixture(0, 1_000, source, "en")])
            return runtime

    sample_rate = 16_000
    time = np.arange(sample_rate) / sample_rate
    waveform = 0.19 * np.sin(2 * np.pi * 132 * time) + 0.11 * np.sin(2 * np.pi * 264 * time)
    samples = np.concatenate([waveform, np.zeros(sample_rate // 2)])
    pcm = (samples * 32_768).astype("<i2").tobytes()
    chunk_bytes = sample_rate * 2 // 5
    pipeline = FixtureOrchestrator(model_dir=tmp_path)
    with translation_app(pipeline=pipeline) as (client, _):
        session_id = create_session(client)
        with client.websocket_connect(f"/ws/sessions/{session_id}") as socket:
            assert socket.receive_json()["type"] == "session_state"
            for offset in range(0, len(pcm), chunk_bytes):
                socket.send_bytes(pcm[offset:offset + chunk_bytes])
            events = receive_events(socket, {"type": "audio_end"})
        errors = [event for event in events if event["type"] == "error"]
        assert errors == []
        assert any(event["type"] == "metrics_tick" and event["active_speakers"] >= 1 for event in events)
        captions = segment_events(events)
        assert captions[0]["text_state"] == "draft"
        assert {caption["id"] for caption in captions} == {captions[0]["id"]}
        stable = captions[-1]
        assert (stable["text_state"], stable["source_text"], stable["translated_text"]) == (
            "stable", source, "请确认排期。",
        )
        assert read_json(client.get(f"/api/sessions/{session_id}"))["segments"] == [stable]

        inject_text(client, session_id, "Another speaker.", "en", "spk_2")
        runtime = pipeline.get_session(session_id)
        runtime.ring.clear()
        corrected = read_json(client.patch(edit_url(session_id, stable["id"]), json={"speaker_id": "spk_2"}))
        assert corrected["segment"]["speaker_id"] == "spk_2"
        assert any(speaker["speaker_id"] == "spk_2" and speaker["frames"] >= 3 for speaker in runtime.diarizer.speakers())


@pytest.mark.parametrize("publish_to_file", [False, True], ids=["stdout", "latest_file"])
def test_benchmarks_missing_and_real_subprocess_report(client, tmp_path, monkeypatch, publish_to_file):
    monkeypatch.setattr(routes, "BENCHMARKS_DIR", tmp_path)
    assert client.get("/api/benchmarks/latest").status_code == 404
    assert client.post("/api/benchmarks/run").status_code == 404
    payload = {"summary": {"baseline": 5, "optimized": 2}, "caveats": ["Fixture"]}
    script = tmp_path / "run_benchmarks.py"
    report = f"import json\nfrom pathlib import Path\nreport = json.dumps({payload!r})\n"
    output = (
        "Path(__file__).with_name('latest.json').write_text(report, encoding='utf-8')\n"
        if publish_to_file else "print(report)\n"
    )
    script.write_text(report + output, encoding="utf-8")
    assert read_json(client.post("/api/benchmarks/run")) == payload
    assert read_json(client.get("/api/benchmarks/latest")) == payload
