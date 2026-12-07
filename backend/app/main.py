from __future__ import annotations

import os
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from .api import routes as api_routes
from .api.loopback import LoopbackCaptureManager
from .api.routes import router as rest_router
from .api.ws import ConnectionManager, router as ws_router
from .domain.state_machine import TranslationService
from .pipeline.orchestrator import PipelineOrchestrator
from .storage.db import Database

ROOT_DIR = Path(__file__).resolve().parents[2]
DEFAULT_DB_PATH = ROOT_DIR / "data" / "translate_system.db"
FRONTEND_DIST_DIR = ROOT_DIR / "frontend" / "dist"


def create_app(db_path: str | Path | None = None) -> FastAPI:
    resolved_db = Path(db_path) if db_path is not None else Path(os.environ.get("TRANSLATE_DB_PATH", str(DEFAULT_DB_PATH)))
    if str(resolved_db) != ":memory:":
        resolved_db.parent.mkdir(parents=True, exist_ok=True)

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        db = Database(resolved_db)
        defer_models = str(resolved_db) != ":memory:" and os.environ.get("LINGUADESK_EAGER_LOAD", "0") != "1"
        orchestrator = PipelineOrchestrator(defer_heavy_models=defer_models)
        service = TranslationService(db, pipeline=orchestrator)
        manager = ConnectionManager()
        loopback = LoopbackCaptureManager()
        api_routes.BENCHMARK_REPORT_DIR = ROOT_DIR / "reports"
        app.state.db = db
        app.state.orchestrator = orchestrator
        app.state.service = service
        app.state.manager = manager
        app.state.loopback = loopback
        if defer_models:
            orchestrator.warmup_models_async()
        try:
            yield
        finally:
            loopback.stop()

    app = FastAPI(
        title="LinguaDesk Offline — Bidirectional ZH↔EN Real-Time Speech Translation",
        version="1.0.0",
        lifespan=lifespan,
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    app.include_router(rest_router)
    app.include_router(ws_router)

    if FRONTEND_DIST_DIR.is_dir():
        assets_dir = FRONTEND_DIST_DIR / "assets"
        if assets_dir.is_dir():
            app.mount("/assets", StaticFiles(directory=str(assets_dir)), name="assets")

        @app.get("/", include_in_schema=False)
        def serve_index():
            return FileResponse(FRONTEND_DIST_DIR / "index.html")

    return app


app = create_app()
