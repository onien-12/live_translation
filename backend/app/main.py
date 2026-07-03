from __future__ import annotations

import logging
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, WebSocket
from fastapi.staticfiles import StaticFiles

from .api.routes import router
from .api.websocket import websocket_endpoint
from .config import Settings, get_settings
from .core.pipeline import TranslationPipeline
from .services.stt import STTClient
from .services.tts import TTSClient
from .services.translator import Translator

log = logging.getLogger(__name__)

def build_pipeline(settings: Settings) -> TranslationPipeline:
    stt = STTClient(settings)
    tts = TTSClient(settings)
    translator = Translator(settings)
    return TranslationPipeline(settings=settings, stt=stt, tts=tts, translator=translator)

@asynccontextmanager
async def lifespan(app: FastAPI):
    settings = get_settings()
    logging.basicConfig(level=settings.log_level.upper())
    pipeline = build_pipeline(settings)
    app.state.pipeline = pipeline
    log.info("backend ready on %s:%s", settings.backend_host, settings.backend_port)
    try:
        yield
    finally:
        await pipeline.aclose()

def create_app(settings: Settings | None = None) -> FastAPI:
    settings = settings or get_settings()
    app = FastAPI(title="translator lol", lifespan=lifespan)
    app.include_router(router)

    static_dir = Path(__file__).resolve().parent / "static"
    app.mount("/static", StaticFiles(directory=str(static_dir)), name="static")

    @app.websocket("/ws")
    async def _ws(websocket: WebSocket):
        pipeline: TranslationPipeline = websocket.app.state.pipeline
        await websocket_endpoint(websocket, pipeline)

    return app

app = create_app()
