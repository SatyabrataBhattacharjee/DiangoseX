# src/ingest_api.py
"""
Minimal ingestion API. Upload wav and metadata; saves file to data/raw_wavs and appends a row to data/manifest_new.csv.
"""

from fastapi import FastAPI, File, UploadFile, Form
import os, uuid, datetime
from pathlib import Path
from src.manifest_utils import append_row

app = FastAPI()
RAW_DIR = Path("data/raw_wavs")
RAW_DIR.mkdir(parents=True, exist_ok=True)
MANIFEST_NEW = "data/manifest_new.csv"

@app.post("/upload")
async def upload_audio(file: UploadFile = File(...), patient_id: str = Form(None), label: str = Form(None), device: str = Form(None)):
    ext = Path(file.filename).suffix or ".wav"
    new_name = f"{uuid.uuid4().hex}{ext}"
    save_path = RAW_DIR / new_name
    with open(save_path, "wb") as f:
        content = await file.read()
        f.write(content)
    row = {
        "filepath": str(save_path.resolve()),
        "patient_id": patient_id if patient_id else "unknown",
        "label": label if label else "",
        "device": device if device else "",
        "uploaded_at": datetime.datetime.utcnow().isoformat()
    }
    append_row(MANIFEST_NEW, row)
    return {"status": "ok", "filepath": str(save_path), "manifest_row": row}
