import csv
import io
import json
import sqlite3
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from threading import RLock
from uuid import uuid4

from pydantic import BaseModel

from ..domain.models import (
    GlossaryEntry,
    HotwordEntry,
    KnowledgeKind,
    RevisionRecord,
    Segment,
    Session,
    Speaker,
    TmEntry,
)


DEFAULT_DB_PATH = Path(__file__).resolve().parents[3] / "data" / "translate_system.db"
KnowledgeEntry = HotwordEntry | GlossaryEntry | TmEntry
KNOWLEDGE_TABLES = {
    "hotwords": ("hotwords", HotwordEntry),
    "glossary": ("glossary", GlossaryEntry),
    "tm": ("translation_memory", TmEntry),
}

SCHEMA = """
CREATE TABLE IF NOT EXISTS sessions (
    id TEXT PRIMARY KEY,
    payload TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS speakers (
    session_id TEXT NOT NULL REFERENCES sessions(id) ON DELETE CASCADE,
    id TEXT NOT NULL,
    payload TEXT NOT NULL,
    PRIMARY KEY (session_id, id)
);
CREATE TABLE IF NOT EXISTS segments (
    session_id TEXT NOT NULL REFERENCES sessions(id) ON DELETE CASCADE,
    id TEXT NOT NULL,
    seq INTEGER NOT NULL,
    speaker_id TEXT NOT NULL,
    payload TEXT NOT NULL,
    alignment TEXT NOT NULL,
    original_source TEXT NOT NULL,
    original_translation TEXT NOT NULL,
    PRIMARY KEY (session_id, id),
    UNIQUE (session_id, seq),
    FOREIGN KEY (session_id, speaker_id) REFERENCES speakers(session_id, id)
);
CREATE TABLE IF NOT EXISTS hotwords (
    id TEXT PRIMARY KEY,
    lookup_key TEXT NOT NULL UNIQUE,
    payload TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS glossary (
    id TEXT PRIMARY KEY,
    lookup_key TEXT NOT NULL UNIQUE,
    payload TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS translation_memory (
    id TEXT PRIMARY KEY,
    lookup_key TEXT NOT NULL UNIQUE,
    payload TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS revision_ledger (
    ordinal INTEGER PRIMARY KEY AUTOINCREMENT,
    id TEXT NOT NULL UNIQUE,
    session_id TEXT NOT NULL,
    segment_id TEXT NOT NULL,
    payload TEXT NOT NULL,
    FOREIGN KEY (session_id, segment_id) REFERENCES segments(session_id, id)
);
CREATE INDEX IF NOT EXISTS revisions_by_session ON revision_ledger(session_id, ordinal);
CREATE TRIGGER IF NOT EXISTS revision_no_replace
BEFORE INSERT ON revision_ledger
WHEN EXISTS (SELECT 1 FROM revision_ledger WHERE id=NEW.id OR ordinal=NEW.ordinal)
BEGIN
    SELECT RAISE(ABORT, 'revision ledger is immutable');
END;
CREATE TRIGGER IF NOT EXISTS revision_no_update
BEFORE UPDATE ON revision_ledger BEGIN
    SELECT RAISE(ABORT, 'revision ledger is immutable');
END;
CREATE TRIGGER IF NOT EXISTS revision_no_delete
BEFORE DELETE ON revision_ledger BEGIN
    SELECT RAISE(ABORT, 'revision ledger is immutable');
END;
CREATE TABLE IF NOT EXISTS speaker_warnings (
    session_id TEXT NOT NULL,
    speaker_id TEXT NOT NULL,
    PRIMARY KEY (session_id, speaker_id),
    FOREIGN KEY (session_id, speaker_id) REFERENCES speakers(session_id, id) ON DELETE CASCADE
);
"""


class Database:
    def __init__(self, path: str | Path = DEFAULT_DB_PATH):
        self.path = str(path)
        self._memory = self.path == ":memory:"
        self._target = f"file:translate-{uuid4().hex}?mode=memory&cache=shared" if self._memory else self.path
        self._lock = RLock()
        if not self._memory:
            Path(self.path).parent.mkdir(parents=True, exist_ok=True)

        init = self.connect()
        try:
            init.execute("PRAGMA journal_mode=WAL")
            init.executescript(SCHEMA)
            for tbl in ("sessions", "speakers", "segments"):
                cols = {row["name"] for row in init.execute(f"PRAGMA table_info({tbl})").fetchall()}
                if "deleted" not in cols:
                    init.execute(f"ALTER TABLE {tbl} ADD COLUMN deleted INTEGER NOT NULL DEFAULT 0")
        except BaseException:
            init.close()
            raise
        self._anchor = init if self._memory else None
        if not self._memory:
            init.close()

    def connect(self) -> sqlite3.Connection:
        connection = sqlite3.connect(
            self._target,
            isolation_level=None,
            check_same_thread=False,
            uri=self._memory,
        )
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA foreign_keys=ON")
        connection.execute("PRAGMA busy_timeout=5000")
        return connection

    @contextmanager
    def transaction(self, *, write: bool = False) -> Iterator["Repository"]:
        with self._lock:
            connection = self.connect()
            try:
                connection.execute("BEGIN IMMEDIATE" if write else "BEGIN")
                yield Repository(connection)
                connection.commit()
            except BaseException:
                connection.rollback()
                raise
            finally:
                connection.close()

    def close(self) -> None:
        with self._lock:
            if self._anchor is not None:
                self._anchor.close()
                self._anchor = None

    def export_revisions_jsonl(self, session_id: str | None = None) -> str:
        with self.transaction() as repo:
            entries = repo.list_revisions(session_id, newest_first=False)
        return "".join(entry.model_dump_json() + "\n" for entry in entries)

    def export_revisions_csv(self, session_id: str | None = None) -> str:
        with self.transaction() as repo:
            entries = repo.list_revisions(session_id, newest_first=False)
        output = io.StringIO(newline="")
        writer = csv.DictWriter(output, fieldnames=list(RevisionRecord.model_fields))
        writer.writeheader()
        writer.writerows(entry.model_dump(mode="json") for entry in entries)
        return output.getvalue()

    @staticmethod
    def _format_srt_ms(ms: int) -> str:
        total_ms = max(0, int(ms))
        hours, rem = divmod(total_ms, 3_600_000)
        minutes, rem = divmod(rem, 60_000)
        seconds, millis = divmod(rem, 1_000)
        return f"{hours:02d}:{minutes:02d}:{seconds:02d},{millis:03d}"

    def export_session_jsonl(self, session_id: str) -> str:
        with self.transaction() as repo:
            segments = repo.list_segments(session_id)
        lines: list[str] = []
        for seg in segments:
            row = {
                "seq": seg.seq,
                "start_ms": seg.start_ms,
                "end_ms": seg.end_ms,
                "speaker_id": seg.speaker_id,
                "speaker_name": seg.speaker_name,
                "source_lang": seg.source_lang,
                "target_lang": seg.target_lang,
                "source_text": seg.source_text,
                "translated_text": seg.translated_text,
                "text_state": seg.text_state,
                "updated_at": seg.updated_at.isoformat(),
            }
            lines.append(json.dumps(row, ensure_ascii=False) + "\n")
        return "".join(lines)

    def export_session_csv(self, session_id: str) -> str:
        with self.transaction() as repo:
            segments = repo.list_segments(session_id)
        output = io.StringIO(newline="")
        output.write("\ufeff")
        fieldnames = [
            "seq",
            "start_time",
            "end_time",
            "speaker",
            "source_lang",
            "target_lang",
            "source_text",
            "translated_text",
        ]
        writer = csv.DictWriter(output, fieldnames=fieldnames)
        writer.writeheader()
        for seg in segments:
            writer.writerow(
                {
                    "seq": seg.seq,
                    "start_time": self._format_srt_ms(seg.start_ms),
                    "end_time": self._format_srt_ms(seg.end_ms),
                    "speaker": seg.speaker_name,
                    "source_lang": seg.source_lang,
                    "target_lang": seg.target_lang,
                    "source_text": seg.source_text,
                    "translated_text": seg.translated_text,
                }
            )
        return output.getvalue()

    def export_session_srt(self, session_id: str) -> str:
        with self.transaction() as repo:
            segments = repo.list_segments(session_id)
        blocks: list[str] = []
        for idx, seg in enumerate(segments, 1):
            start_ms = max(0, int(seg.start_ms))
            end_ms = max(int(seg.end_ms), start_ms + 1000)
            src = (seg.source_text or "").strip()
            tgt = (seg.translated_text or "").strip()
            spk = (seg.speaker_name or "").strip()
            prefix = f"[{spk}] " if spk else ""
            lines = [
                str(idx),
                f"{self._format_srt_ms(start_ms)} --> {self._format_srt_ms(end_ms)}",
            ]
            if src:
                lines.append(f"{prefix}{src}")
            if tgt:
                lines.append(tgt if src else f"{prefix}{tgt}")
            blocks.append("\n".join(lines))
        return ("\n\n".join(blocks) + "\n") if blocks else ""


class Repository:
    def __init__(self, connection: sqlite3.Connection):
        self._db = connection

    def _one(self, model: type[BaseModel], sql: str, args: tuple):
        row = self._db.execute(sql, args).fetchone()
        return model.model_validate_json(row["payload"]) if row is not None else None

    def _many(self, model: type[BaseModel], sql: str, args: tuple = ()):
        return [model.model_validate_json(row["payload"]) for row in self._db.execute(sql, args)]

    def save_session(self, session: Session) -> None:
        self._db.execute(
            """INSERT INTO sessions (id, payload, deleted) VALUES (?, ?, 0)
               ON CONFLICT(id) DO UPDATE SET payload=excluded.payload, deleted=0""",
            (session.id, session.model_dump_json()),
        )

    def get_session(self, session_id: str) -> Session | None:
        return self._one(Session, "SELECT payload FROM sessions WHERE id=? AND deleted=0", (session_id,))

    def list_sessions(self) -> list[Session]:
        return self._many(Session, "SELECT payload FROM sessions WHERE deleted=0 ORDER BY rowid DESC")

    def delete_session(self, session_id: str) -> bool:
        has_rev = self._db.execute(
            "SELECT 1 FROM revision_ledger WHERE session_id=? LIMIT 1",
            (session_id,),
        ).fetchone()
        if has_rev is not None:
            return (
                self._db.execute(
                    "UPDATE sessions SET deleted=1 WHERE id=? AND deleted=0",
                    (session_id,),
                ).rowcount
                == 1
            )
        return self._db.execute("DELETE FROM sessions WHERE id=?", (session_id,)).rowcount == 1

    def save_speaker(self, speaker: Speaker) -> None:
        self._db.execute(
            """INSERT INTO speakers (session_id, id, payload, deleted) VALUES (?, ?, ?, 0)
               ON CONFLICT(session_id, id) DO UPDATE SET payload=excluded.payload, deleted=0""",
            (speaker.session_id, speaker.id, speaker.model_dump_json()),
        )

    def get_speaker(self, session_id: str, speaker_id: str) -> Speaker | None:
        return self._one(
            Speaker,
            "SELECT payload FROM speakers WHERE session_id=? AND id=? AND deleted=0",
            (session_id, speaker_id),
        )

    def list_speakers(self, session_id: str) -> list[Speaker]:
        return self._many(
            Speaker,
            "SELECT payload FROM speakers WHERE session_id=? AND deleted=0 ORDER BY rowid",
            (session_id,),
        )

    def delete_speaker(self, session_id: str, speaker_id: str) -> bool:
        seg_ids = [
            row["id"]
            for row in self._db.execute(
                "SELECT id FROM segments WHERE session_id=? AND speaker_id=? AND deleted=0",
                (session_id, speaker_id),
            ).fetchall()
        ]
        for seg_id in seg_ids:
            self.delete_segment(session_id, seg_id)
        remaining = self._db.execute(
            "SELECT 1 FROM segments WHERE session_id=? AND speaker_id=? LIMIT 1",
            (session_id, speaker_id),
        ).fetchone()
        if remaining is not None:
            return (
                self._db.execute(
                    "UPDATE speakers SET deleted=1 WHERE session_id=? AND id=? AND deleted=0",
                    (session_id, speaker_id),
                ).rowcount
                == 1
            )
        return (
            self._db.execute(
                "DELETE FROM speakers WHERE session_id=? AND id=?",
                (session_id, speaker_id),
            ).rowcount
            == 1
        )

    def next_seq(self, session_id: str) -> int:
        return self._db.execute(
            "SELECT coalesce(max(seq), 0) + 1 FROM segments WHERE session_id=?", (session_id,)
        ).fetchone()[0]

    def last_end_ms(self, session_id: str) -> int:
        row = self._db.execute(
            "SELECT payload FROM segments WHERE session_id=? AND deleted=0 ORDER BY seq DESC LIMIT 1", (session_id,)
        ).fetchone()
        return Segment.model_validate_json(row["payload"]).end_ms if row is not None else 0

    def save_segment(
        self,
        segment: Segment,
        alignment: list[tuple[str, str]] | None = None,
        *,
        capture_original: bool = False,
    ) -> None:
        self._db.execute(
            """INSERT INTO segments (
                 session_id, id, seq, speaker_id, payload, alignment, original_source, original_translation, deleted
               ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, 0)
               ON CONFLICT(session_id, id) DO UPDATE SET speaker_id=excluded.speaker_id,
                 payload=excluded.payload,
                 deleted=0,
                 alignment=CASE WHEN ? THEN excluded.alignment ELSE segments.alignment END,
                 original_source=CASE WHEN ? THEN excluded.original_source ELSE segments.original_source END,
                 original_translation=CASE WHEN ? THEN excluded.original_translation ELSE segments.original_translation END""",
            (
                segment.session_id,
                segment.id,
                segment.seq,
                segment.speaker_id,
                segment.model_dump_json(),
                json.dumps(alignment or [], ensure_ascii=False),
                segment.source_text,
                segment.translated_text,
                alignment is not None,
                capture_original,
                capture_original,
            ),
        )

    def get_segment(self, session_id: str, segment_id: str) -> Segment | None:
        return self._one(
            Segment,
            "SELECT payload FROM segments WHERE session_id=? AND id=? AND deleted=0",
            (session_id, segment_id),
        )

    def list_segments(self, session_id: str, speaker_id: str | None = None) -> list[Segment]:
        if speaker_id is None:
            return self._many(
                Segment,
                "SELECT payload FROM segments WHERE session_id=? AND deleted=0 ORDER BY seq",
                (session_id,),
            )
        return self._many(
            Segment,
            "SELECT payload FROM segments WHERE session_id=? AND speaker_id=? AND deleted=0 ORDER BY seq",
            (session_id, speaker_id),
        )

    def delete_segment(self, session_id: str, segment_id: str) -> bool:
        has_rev = self._db.execute(
            "SELECT 1 FROM revision_ledger WHERE session_id=? AND segment_id=? LIMIT 1",
            (session_id, segment_id),
        ).fetchone()
        if has_rev is not None:
            return (
                self._db.execute(
                    "UPDATE segments SET deleted=1 WHERE session_id=? AND id=? AND deleted=0",
                    (session_id, segment_id),
                ).rowcount
                == 1
            )
        return (
            self._db.execute(
                "DELETE FROM segments WHERE session_id=? AND id=?",
                (session_id, segment_id),
            ).rowcount
            == 1
        )

    def segment_provenance(self, segment: Segment) -> tuple[list[tuple[str, str]], str, str]:
        row = self._db.execute(
            "SELECT alignment, original_source, original_translation FROM segments WHERE session_id=? AND id=?",
            (segment.session_id, segment.id),
        ).fetchone()
        return [tuple(pair) for pair in json.loads(row["alignment"])], row["original_source"], row["original_translation"]

    def mark_warning(self, speaker: Speaker) -> bool:
        return self._db.execute(
            "INSERT INTO speaker_warnings VALUES (?, ?) ON CONFLICT DO NOTHING",
            (speaker.session_id, speaker.id),
        ).rowcount == 1

    def get_knowledge(self, kind: KnowledgeKind, entry_id: str) -> KnowledgeEntry | None:
        table, model = KNOWLEDGE_TABLES[kind]
        return self._one(model, f"SELECT payload FROM {table} WHERE id=?", (entry_id,))

    def list_knowledge(self, kind: KnowledgeKind) -> list[KnowledgeEntry]:
        table, model = KNOWLEDGE_TABLES[kind]
        return self._many(model, f"SELECT payload FROM {table} ORDER BY rowid")

    def save_knowledge(self, kind: KnowledgeKind, key: tuple, entry: KnowledgeEntry) -> KnowledgeEntry:
        table, model = KNOWLEDGE_TABLES[kind]
        lookup_key = json.dumps(key, ensure_ascii=False)
        previous = self._one(model, f"SELECT payload FROM {table} WHERE lookup_key=?", (lookup_key,))
        if previous is not None:
            updates = {"id": previous.id, "created_at": previous.created_at}
            if isinstance(previous, TmEntry):
                updates["hit_count"] = previous.hit_count
            entry = entry.model_copy(update=updates)
        self._db.execute(
            f"""INSERT INTO {table} VALUES (?, ?, ?)
                ON CONFLICT(lookup_key) DO UPDATE SET payload=excluded.payload""",
            (entry.id, lookup_key, entry.model_dump_json()),
        )
        return entry

    def count_tm_hit(self, entry: TmEntry) -> None:
        updated = entry.model_copy(update={"hit_count": entry.hit_count + 1})
        self._db.execute("UPDATE translation_memory SET payload=? WHERE id=?", (updated.model_dump_json(), entry.id))

    def delete_knowledge(self, kind: KnowledgeKind, entry_id: str) -> bool:
        table, _ = KNOWLEDGE_TABLES[kind]
        return self._db.execute(f"DELETE FROM {table} WHERE id=?", (entry_id,)).rowcount == 1

    def append_revision(self, entry: RevisionRecord) -> None:
        self._db.execute(
            "INSERT INTO revision_ledger(id, session_id, segment_id, payload) VALUES (?, ?, ?, ?)",
            (entry.id, entry.session_id, entry.segment_id, entry.model_dump_json()),
        )

    def list_revisions(
        self, session_id: str | None = None, limit: int | None = None, *, newest_first: bool = True,
    ) -> list[RevisionRecord]:
        query = "SELECT payload FROM revision_ledger"
        args = []
        if session_id is not None:
            query += " WHERE session_id=?"
            args.append(session_id)
        query += " ORDER BY ordinal DESC" if newest_first else " ORDER BY ordinal"
        if limit is not None:
            query += " LIMIT ?"
            args.append(limit)
        return self._many(RevisionRecord, query, tuple(args))
