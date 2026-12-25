"""Public HTTP entry point. The internal Streamlit routes stay private."""

import os
import secrets
from urllib.parse import urlsplit

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

code = os.environ.get("OCR_ACCESS_CODE", "").encode("utf8")
origin = os.environ.get("WEB_ORIGIN", "").rstrip("/")
host = urlsplit(origin)
local = host.hostname in {"localhost", "127.0.0.1"} and host.scheme == "http"
if (
    not host.hostname
    or (host.scheme != "https" and not local)
    or host.path
    or host.query
    or host.fragment
    or host.username
):
    raise RuntimeError("Set WEB_ORIGIN to the exact HTTPS origin of the frontend")
if len(code) < 16 or not code.isascii() or any(c <= 32 or c >= 127 for c in code):
    raise RuntimeError(
        "Set OCR_ACCESS_CODE to at least 16 printable ASCII characters without spaces"
    )


def create_app(predict, lifespan=None):
    app = FastAPI(lifespan=lifespan, docs_url=None, redoc_url=None, openapi_url=None)

    @app.middleware("http")
    async def gate(request, call_next):
        if request.url.path == "/predict":
            supplied = request.headers.get("authorization", "").encode("utf8")
            if not secrets.compare_digest(supplied, b"Bearer " + code):
                return JSONResponse({"detail": "Unauthorized"}, status_code=401)
            length = request.headers.get("content-length", "")
            if not length.isdecimal() or len(length) > 12 or int(length) > 31 * 1024**2:
                return JSONResponse(
                    {"detail": "Missing or excessive payload length"}, status_code=413
                )
        response = await call_next(request)
        response.headers["Cache-Control"] = "no-store"
        return response

    app.add_middleware(
        CORSMiddleware,
        allow_origins=[origin],
        allow_methods=["GET", "POST"],
        allow_headers=["Authorization", "Content-Type"],
    )

    @app.get("/health")
    def health():
        return {"ready": True}

    app.post("/predict")(predict)
    return app
