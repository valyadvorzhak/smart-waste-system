"""AI service: waste detection on a frame and event formation over an episode of frames.

/detect-photo     – single frame: detections with real confidences and fractions (for diagnostics);
/analyze-episode  – video or several photos from one site camera: detector on every k-th frame,
                    temporal aggregation with abstention (aggregation.py) and an event sent to core.
"""
import os
import tempfile
import time

import cv2
import requests
import uvicorn
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from ultralytics import YOLO

from aggregation import aggregate, first_hit
from waste_fractions import container_of, to_fraction

MODEL_PATH = os.getenv("MODEL_PATH", "models/best.pt")
CORE_URL = os.getenv("CORE_URL", "http://127.0.0.1:8000")
CONF_MIN = float(os.getenv("CONF_MIN", 0.15))      # detector output threshold
TAU = float(os.getenv("TAU", 0.5))                  # frame-level confidence threshold
TAU_LOW = float(os.getenv("TAU_LOW", 0.25))         # presence threshold for abstention
RHO = float(os.getenv("RHO", 0.5))                  # required share of frames

app = FastAPI(title="Smart Waste AI API")
model = YOLO(MODEL_PATH, task="detect") if os.path.exists(MODEL_PATH) else None
print(("✅ Модель завантажена: " if model else "❌ Модель не знайдено: ") + MODEL_PATH)


def detect(frame):
    if model is None:
        raise HTTPException(503, "Модель не завантажена")
    r = model(frame, conf=CONF_MIN, verbose=False)[0]
    out = []
    for b in r.boxes:
        label = model.names[int(b.cls[0])]
        out.append((tuple(round(float(v), 1) for v in b.xyxy[0].tolist()), label, float(b.conf[0])))
    return out


def _save(upload: UploadFile) -> str:
    suffix = os.path.splitext(upload.filename)[1].lower()
    fd, path = tempfile.mkstemp(suffix=suffix)
    with os.fdopen(fd, "wb") as f:
        f.write(upload.file.read())
    return path


@app.get("/health")
def health():
    return {"status": "ok", "model": MODEL_PATH if model else None, "tau": TAU, "rho": RHO}


@app.post("/detect-photo")
async def detect_photo(file: UploadFile = File(...)):
    path = _save(file)
    try:
        img = cv2.imread(path)
        if img is None:
            raise HTTPException(400, "Не вдалося прочитати зображення")
        t0 = time.perf_counter()
        dets = detect(img)
        ms = (time.perf_counter() - t0) * 1000
    finally:
        os.remove(path)
    return {"inference_ms": round(ms, 1),
            "detections": [{"box": b, "class": c, "fraction": to_fraction(c), "confidence": round(p, 3)}
                           for b, c, p in dets]}


def _frames_from_uploads(files, every_k, max_frames):
    frames = []
    for up in files:
        path = _save(up)
        try:
            if path.endswith((".mp4", ".avi", ".mov", ".mkv")):
                cap = cv2.VideoCapture(path)
                i = 0
                while cap.isOpened() and len(frames) < max_frames:
                    ok, fr = cap.read()
                    if not ok:
                        break
                    if i % every_k == 0:
                        frames.append(fr)
                    i += 1
                cap.release()
            else:
                img = cv2.imread(path)
                if img is not None:
                    frames.append(img)
        finally:
            os.remove(path)
    return frames


@app.post("/analyze-episode")
async def analyze_episode(files: list[UploadFile] = File(...), site_id: str = Form("S00"),
                          expected_fraction: str = Form(""), every_k: int = Form(10),
                          max_frames: int = Form(30), send: bool = Form(True)):
    """expected_fraction: if the camera looks into a separate-collection container of this fraction,
    other accepted fractions mean contamination; otherwise accepted fractions are litter near containers."""
    frames = _frames_from_uploads(files, every_k, max_frames)
    if not frames:
        raise HTTPException(400, "Немає кадрів для аналізу")
    t0 = time.perf_counter()
    per_frame = [detect(f) for f in frames]
    ms = (time.perf_counter() - t0) * 1000 / len(frames)
    res = aggregate(per_frame, tau=TAU, tau_low=TAU_LOW, rho=RHO)
    events = []
    if res.uncertain:
        events.append({"type": "uncertain", "fraction": None, "confidence": 0.0, "support": 0.0})
    for f in res.accepted:
        if expected_fraction and container_of(f) == container_of(expected_fraction):
            continue  # e.g. a can in the "plastic and metal" container is not contamination
        events.append({"type": "contamination" if expected_fraction else "litter", "fraction": f,
                       "confidence": res.confidence[f], "support": res.support[f]})
    sent = []
    if send:
        for e in events:
            try:
                r = requests.post(f"{CORE_URL}/api/events", timeout=10, json={
                    "site_id": site_id, "n_frames": res.n_frames,
                    "details": {"expected_fraction": expected_fraction or None}, **e})
                sent.append(r.json().get("id"))
            except Exception as ex:
                print("❌ Core недоступний:", ex)
    return {"n_frames": res.n_frames, "ms_per_frame": round(ms, 1), "support": res.support,
            "accepted": res.accepted, "uncertain": res.uncertain, "events": events, "event_ids": sent,
            "first_hit_baseline": first_hit(per_frame, tau=TAU)}


if __name__ == "__main__":
    uvicorn.run("main:app", host="0.0.0.0", port=8002)
