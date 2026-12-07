from __future__ import annotations

import asyncio
from dataclasses import dataclass, field
from weakref import WeakValueDictionary

from anyio import CancelScope, create_task_group, fail_after, move_on_after
from fastapi import APIRouter, WebSocket, WebSocketDisconnect
from fastapi.concurrency import run_in_threadpool
from fastapi.encoders import jsonable_encoder
from pydantic import TypeAdapter, ValidationError

from ..domain.models import AudioEnd, Ping, TextUtterance, WebSocketCommand
from ..domain.state_machine import DomainError, TranslationService
from .audio import PCM_WIDTHS, valid_pcm

router = APIRouter()
_MAX_AUDIO_FRAME = 1 << 20
_MAX_JSON_FRAME = 64 * 1024
_AUDIO_IDLE_SECONDS = 1.0
Event = dict[str, object]


_message = TypeAdapter(WebSocketCommand)


@dataclass(eq=False, slots=True)
class _Client:
    outbox: asyncio.Queue[Event | None] = field(default_factory=lambda: asyncio.Queue(maxsize=256))
    last_audio_at: float = 0.0


class ConnectionManager:
    def __init__(self) -> None:
        self._clients: dict[str, set[_Client]] = {}
        self._session_locks: WeakValueDictionary[str, asyncio.Lock] = WeakValueDictionary()
        self._audio_sources: dict[str, object] = {}
        self.benchmark_lock = asyncio.Lock()

    def session_lock(self, session_id: str) -> asyncio.Lock:
        lock = self._session_locks.get(session_id)
        if lock is None:
            lock = asyncio.Lock()
            self._session_locks[session_id] = lock
        return lock

    def connect(self, session_id: str) -> _Client:
        client = _Client()
        self._clients.setdefault(session_id, set()).add(client)
        return client

    def disconnect(self, session_id: str, client: _Client) -> None:
        clients = self._clients.get(session_id)
        if clients is not None:
            clients.discard(client)
            if not clients:
                del self._clients[session_id]

    def send(self, session_id: str, client: _Client, event: Event) -> None:
        if client not in self._clients.get(session_id, ()):
            return
        try:
            client.outbox.put_nowait(event)
        except asyncio.QueueFull:
            self.disconnect(session_id, client)
            while not client.outbox.empty():
                client.outbox.get_nowait()
            client.outbox.put_nowait(None)

    def broadcast(self, session_id: str, events: list[Event]) -> None:
        for event in events:
            payload = jsonable_encoder(event)
            for client in tuple(self._clients.get(session_id, ())):
                self.send(session_id, client, payload)

    def claim_audio(self, session_id: str, source: object) -> bool:
        return self._audio_sources.setdefault(session_id, source) is source

    def owns_audio(self, session_id: str, source: object) -> bool:
        return self._audio_sources.get(session_id) is source

    def release_audio(self, session_id: str, source: object) -> bool:
        if self.owns_audio(session_id, source):
            del self._audio_sources[session_id]
            return True
        return False


async def _send_events(websocket: WebSocket, client: _Client, scope: CancelScope) -> None:
    try:
        while True:
            event = await client.outbox.get()
            with fail_after(5):
                if event is None:
                    await websocket.close(code=1013, reason="Client is falling behind")
                    return
                await websocket.send_json(event)
    except (OSError, RuntimeError, TimeoutError, WebSocketDisconnect):
        pass
    finally:
        scope.cancel()


async def _finish_audio(
    manager: ConnectionManager,
    service: TranslationService,
    session_id: str,
    client: _Client,
    encoding: str,
) -> None:
    if manager.release_audio(session_id, client):
        events = await run_in_threadpool(
            service.ingest_pcm, session_id, b"", sample_format=encoding, final=True
        )
        manager.broadcast(session_id, events)


async def _handle_message(
    incoming: dict,
    service: TranslationService,
    manager: ConnectionManager,
    session_id: str,
    client: _Client,
    encoding: str,
) -> None:
    frame = incoming.get("bytes")
    if frame is not None:
        if len(frame) > _MAX_AUDIO_FRAME or not valid_pcm(frame, encoding):
            manager.send(session_id, client, {"type": "error", "message": "Invalid PCM frame"})
            return
        already_streaming = manager.owns_audio(session_id, client)
        if not manager.claim_audio(session_id, client):
            manager.send(session_id, client, {"type": "error", "status": 409, "message": "Session audio input is in use"})
            return
        try:
            events = await run_in_threadpool(service.ingest_pcm, session_id, frame, sample_format=encoding)
        except DomainError:
            if not already_streaming:
                manager.release_audio(session_id, client)
            raise
        client.last_audio_at = asyncio.get_running_loop().time()
        manager.broadcast(session_id, events)
        return

    raw = incoming.get("text")
    if raw is None or len(raw) > _MAX_JSON_FRAME:
        manager.send(session_id, client, {"type": "error", "message": "Invalid JSON frame length"})
        return
    try:
        message = _message.validate_json(raw)
    except ValidationError:
        manager.send(session_id, client, {"type": "error", "message": "Invalid WebSocket message"})
        return

    if isinstance(message, Ping):
        manager.send(session_id, client, {"type": "pong"})
    elif isinstance(message, AudioEnd):
        await _finish_audio(manager, service, session_id, client, encoding)
    elif isinstance(message, TextUtterance):
        events = await run_in_threadpool(
            service.ingest_text, session_id, message.text, message.lang, message.speaker_hint
        )
        manager.broadcast(session_id, events)
    else:
        segment = await run_in_threadpool(service.refine_segment, session_id, message.segment_id)
        manager.broadcast(session_id, [{"type": "segment_upsert", "segment": segment}])


@router.websocket("/ws/sessions/{session_id}")
async def session_socket(websocket: WebSocket, session_id: str) -> None:
    service: TranslationService = websocket.app.state.service
    manager: ConnectionManager = websocket.app.state.manager
    encoding = websocket.query_params.get("encoding", "int16")
    if encoding not in PCM_WIDTHS:
        await websocket.close(code=1003, reason="Unsupported PCM encoding")
        return

    async with manager.session_lock(session_id):
        try:
            snapshot = await run_in_threadpool(service.get_session, session_id)
        except DomainError as error:
            await websocket.close(code=4404, reason=str(error))
            return
        await websocket.accept()
        client = manager.connect(session_id)
        manager.send(session_id, client, {"type": "session_state", **jsonable_encoder(snapshot)})

    try:
        loop = asyncio.get_running_loop()
        async with create_task_group() as group:
            group.start_soon(_send_events, websocket, client, group.cancel_scope)
            try:
                while True:
                    idle_seconds = None
                    if manager.owns_audio(session_id, client):
                        idle_seconds = max(0, client.last_audio_at + _AUDIO_IDLE_SECONDS - loop.time())
                    incoming = None
                    with move_on_after(idle_seconds):
                        incoming = await websocket.receive()
                    if incoming is None:
                        async with manager.session_lock(session_id):
                            try:
                                await _finish_audio(manager, service, session_id, client, encoding)
                            except DomainError as error:
                                manager.send(session_id, client, {
                                    "type": "error", "status": error.status_code, "message": str(error)
                                })
                        continue
                    if incoming["type"] == "websocket.disconnect":
                        break
                    async with manager.session_lock(session_id):
                        try:
                            await _handle_message(incoming, service, manager, session_id, client, encoding)
                        except DomainError as error:
                            manager.send(session_id, client, {
                                "type": "error", "status": error.status_code, "message": str(error)
                            })
            finally:
                group.cancel_scope.cancel()
    finally:
        with CancelScope(shield=True):
            async with manager.session_lock(session_id):
                manager.disconnect(session_id, client)
                try:
                    await _finish_audio(manager, service, session_id, client, encoding)
                except DomainError:
                    pass
