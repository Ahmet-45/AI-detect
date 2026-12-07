"""Web sunucusu. Çalıştırmak için: baslat.bat  (ya da: .venv\\Scripts\\python -m uvicorn app.main:app)

Ortam değişkenleri:
    IZ_NO_LM=1   ikinci görüş modelini (GPU) yükleme. Sınıflandırıcı ve veri sayfası çalışır.
"""

from __future__ import annotations

import os
import threading
import traceback
from contextlib import asynccontextmanager

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from .analysis import analyze_text
from .calibration import SOURCES, TrainingJob, data_summary, save_pasted
from .classifier import Classifier
from .config import ROOT, load_config, save_config
from .extract import SUPPORTED, extract_text
from .lm import LMScorer

MAX_CHARS = 300_000
MAX_FILE_BYTES = 20 * 1024 * 1024

cfg = load_config()
classifier: Classifier | None = None
lm: LMScorer | None = None
status = {
    "classifier": "loading",       # loading | ready | missing
    "lm": "off",                   # off | loading | ready | error
    "lm_message": "",
}
job = TrainingJob()


def _apply_training(clf: Classifier, lm_report: dict | None) -> None:
    global classifier
    # İkinci görüş raporu: bu eğitimde hesaplanmadıysa öncekini koru
    if lm_report:
        clf.meta["lm"] = lm_report
    elif classifier and "lm" in classifier.meta:
        clf.meta["lm"] = classifier.meta["lm"]
    clf.save()
    classifier = clf
    status["classifier"] = "ready"
    if lm_report:
        cfg.lm_method = lm_report["method"]
        cfg.lm_threshold_ai = round(lm_report["thresholds"]["ai"], 4)
        cfg.lm_threshold_human = round(lm_report["thresholds"]["human"], 4)
        save_config(cfg)


def _load_classifier() -> None:
    global classifier
    classifier = Classifier.load()
    if classifier:
        status["classifier"] = "ready"
    else:
        # İlk çalıştırma: veriyle hemen eğit (CPU, ~1 dk)
        status["classifier"] = "missing"
        job.start(cfg, None, _apply_training)


def _load_lm() -> None:
    global lm
    try:
        status.update(lm="loading")
        lm = LMScorer(cfg.lm_model, cfg.lm_quant, cfg.max_tokens, on_status=lambda m: status.update(lm_message=m))
        status.update(lm="ready", lm_message="")
    except Exception as exc:  # noqa: BLE001
        traceback.print_exc()
        status.update(lm="error", lm_message=str(exc))


@asynccontextmanager
async def lifespan(_: FastAPI):
    _load_classifier()
    if cfg.lm_model and not os.environ.get("IZ_NO_LM"):
        threading.Thread(target=_load_lm, daemon=True).start()
    yield


app = FastAPI(title="İz — yapay zekâ izi dedektörü", lifespan=lifespan)
app.mount("/static", StaticFiles(directory=ROOT / "static"), name="static")


class TextIn(BaseModel):
    text: str


class SampleIn(BaseModel):
    text: str
    source: str


def _run(text: str, source: str) -> dict:
    if classifier is None:
        raise HTTPException(503, "Sınıflandırıcı henüz hazır değil (ilk eğitim sürüyor olabilir). Biraz sonra tekrar dene.")
    text = text.strip()
    if not text:
        raise HTTPException(400, "İncelenecek metin yok.")
    if len(text) > MAX_CHARS:
        raise HTTPException(413, f"Metin çok uzun (en fazla {MAX_CHARS:,} karakter).")
    try:
        result = analyze_text(text, classifier, lm, cfg)
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc
    result["source"] = source
    return result


@app.get("/")
def index():
    return FileResponse(ROOT / "static" / "index.html")


@app.get("/api/status")
def get_status():
    meta = classifier.meta if classifier else None
    return {
        **status,
        "lm_model": cfg.lm_model,
        "lm_method": cfg.lm_method,
        "classifier_meta": meta and {k: meta[k] for k in ("trained_at", "n_human", "n_ai", "auroc")},
        "training": job.state["state"] == "running",
    }


@app.post("/api/analyze")
def analyze(body: TextIn):
    return _run(body.text, "Yapıştırılan metin")


@app.post("/api/analyze-file")
def analyze_file(file: UploadFile = File(...)):
    data = file.file.read(MAX_FILE_BYTES + 1)
    if len(data) > MAX_FILE_BYTES:
        raise HTTPException(413, "Dosya 20 MB'tan büyük.")
    try:
        text = extract_text(file.filename or "", data)
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc
    except Exception as exc:  # bozuk dosya vb.
        raise HTTPException(400, f"Dosya okunamadı: {exc}") from exc
    return _run(text, file.filename or "Dosya")


@app.get("/api/supported")
def supported():
    return sorted(SUPPORTED)


# ---------------------------------------------------------------- veri ve eğitim

def _model_view() -> dict:
    return {
        "classifier": classifier.meta if classifier else None,
        "lm": {
            "model": cfg.lm_model, "status": status["lm"], "method": cfg.lm_method,
            "threshold_ai": cfg.lm_threshold_ai, "threshold_human": cfg.lm_threshold_human,
        },
    }


@app.get("/api/data")
def get_data():
    return {"summary": data_summary(), "model": _model_view(), "sources": list(SOURCES)}


@app.post("/api/data")
def add_data(body: SampleIn):
    if len(body.text) > MAX_CHARS:
        raise HTTPException(413, "Metin çok uzun.")
    try:
        result = save_pasted(body.text, body.source)
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc
    if result["found"] == 0:
        raise HTTPException(400, "Kaydedilecek metin bulunamadı. Her metin en az 60 kelime olmalı.")
    return {**result, "summary": data_summary()}


@app.post("/api/train")
def start_training():
    if not job.start(cfg, lm if status["lm"] == "ready" else None, _apply_training):
        raise HTTPException(409, "Eğitim zaten çalışıyor.")
    return job.state


@app.get("/api/train")
def training_status():
    return {**job.state, "model": _model_view()}
