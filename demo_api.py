"""Small inference API for the static GitHub Pages demo.

Run from the repository root with: uvicorn demo_api:app --host 0.0.0.0 --port 8000
Deploy this service separately from GitHub Pages and set MUSIC_DEMO_API in docs/index.html
or before app.js loads (window.MUSIC_DEMO_API = "https://your-api.example").
"""
from __future__ import annotations

import os
import tempfile
from pathlib import Path

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware

from recommender.add_piece import classify

MAX_BYTES = 15 * 1024 * 1024
ALLOWED = {".mid", ".midi", ".mxl", ".xml", ".musicxml", ".krn", ".abc"}
app = FastAPI(title="Music Explorer inference API", version="1.0")
origins = [x.strip() for x in os.getenv("MUSIC_DEMO_ORIGINS", "*").split(",") if x.strip()]
app.add_middleware(CORSMiddleware, allow_origins=origins, allow_methods=["GET", "POST"], allow_headers=["*"])


@app.get("/health")
def health():
    return {"ok": True}


@app.post("/classify")
async def classify_upload(file: UploadFile = File(...), is_folk: bool = Form(False)):
    suffix = Path(file.filename or "piece").suffix.lower()
    if suffix not in ALLOWED:
        raise HTTPException(400, "Upload MIDI or MusicXML (.mid, .midi, .mxl, .xml, .musicxml, .krn, .abc).")
    content = await file.read(MAX_BYTES + 1)
    if not content or len(content) > MAX_BYTES:
        raise HTTPException(413, "File must be between 1 byte and 15 MB.")
    try:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / ("piece" + suffix)
            path.write_bytes(content)
            labels, _embedding = classify(path)
    except Exception as exc:
        raise HTTPException(422, f"Could not read or classify this score: {exc}") from exc
    return {**labels, "is_folk": is_folk}
