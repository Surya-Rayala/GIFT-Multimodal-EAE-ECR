"""FastAPI application for the Map Markers sidecar."""
from __future__ import annotations

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from .routers import markers, media


def create_app() -> FastAPI:
    app = FastAPI(
        title="Map Markers Sidecar",
        version="1.0.0",
        docs_url="/docs",
        redoc_url=None,
    )

    app.add_middleware(
        CORSMiddleware,
        # Map Markers' Vite dev server runs on 5175 (analysis viewer 5173,
        # config builder 5176), plus the Tauri webview origins.
        allow_origins=[
            "tauri://localhost",
            "https://tauri.localhost",
            "http://localhost:5175",
            "http://127.0.0.1:5175",
        ],
        allow_credentials=False,
        allow_methods=["GET", "POST"],
        allow_headers=["Range", "Content-Type"],
        expose_headers=["Content-Range", "Content-Length", "Accept-Ranges"],
    )

    app.include_router(media.router)
    app.include_router(markers.router)

    @app.get("/health")
    def health() -> dict:
        return {"ok": True, "service": "map-markers-sidecar"}

    return app


app = create_app()
