"""FastAPI application for the Config Builder sidecar."""
from __future__ import annotations

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from .routers import config, room


def create_app() -> FastAPI:
    app = FastAPI(
        title="Config Builder Sidecar",
        version="1.0.0",
        docs_url="/docs",
        redoc_url=None,
    )

    app.add_middleware(
        CORSMiddleware,
        # Config Builder's Vite dev server runs on 5176 (analysis viewer 5173,
        # mapper 5174, scaled point viewer 5175), plus the Tauri webview origins.
        allow_origins=[
            "tauri://localhost",
            "https://tauri.localhost",
            "http://localhost:5176",
            "http://127.0.0.1:5176",
        ],
        allow_credentials=False,
        allow_methods=["GET", "POST"],
        allow_headers=["Content-Type"],
    )

    app.include_router(config.router)
    app.include_router(room.router)

    @app.get("/health")
    def health() -> dict:
        return {"ok": True, "service": "config-builder-sidecar"}

    return app


app = create_app()
