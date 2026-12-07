"""Veri yönetimi, eğitim ve kalibrasyon.

data/human/<kaynak>_<id>.txt   insan metinleri  (kaynak: wiki, haber, web, insan)
data/ai/<kaynak>_<id>.txt      AI metinleri     (kaynak: gemini, chatgpt, claude, diger)

"Modeli eğit" işi iki adımdır:
  1) Sınıflandırıcı (ana motor) eğitilir ve eşikleri çapraz doğrulamayla seçilir. CPU, ~1 dk.
  2) İkinci görüş modeli (varsa) bütün örnekleri skorlar, en iyi yöntem ve eşikler seçilir.
     Skorlar önbelleğe alınır; yalnızca yeni metinler hesaplanır.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
import threading
from pathlib import Path
from typing import Callable

from .analysis import build_segments, word_count
from .classifier import Classifier, train
from .config import ROOT, Config, save_config
from .lm import METHODS, LMScorer, LMStats
from .metrics import auroc, choose_thresholds, classify

DATA = ROOT / "data"
LM_CACHE_PATH = DATA / ".lm_cache.json"
KIND_DIRS = {"human": DATA / "human", "ai": DATA / "ai"}

# Arayüzde seçilebilen kaynaklar -> (sınıf, dosya öneki)
SOURCES = {
    "gemini": ("ai", "gemini"),
    "chatgpt": ("ai", "chatgpt"),
    "claude": ("ai", "claude"),
    "diger_ai": ("ai", "diger"),
    "insan": ("human", "insan"),
}
MIN_SAMPLE_WORDS = 60

# "### METİN 3 ###", "**Metin 3**", "METİN 3:", "--- METİN 3 ---" gibi ayraç satırları
MARKER = re.compile(r"^[ \t#*=\-_>|]*(?:METİN|METIN|Metin|metin)\s*\d+\b[^\n]{0,60}$", re.MULTILINE)
END_MARKER = re.compile(r"^[ \t#*=\-_>|]*SON[ \t#*=\-_|]*$", re.MULTILINE)


# ---------------------------------------------------------------- veri ekleme

def strip_markdown(text: str) -> str:
    lines = []
    for line in text.splitlines():
        line = re.sub(r"^\s{0,3}#{1,6}\s*", "", line)           # başlık işaretleri
        line = re.sub(r"^\s*(?:[-*•+]|\d+[.)])\s+", "", line)     # madde işaretleri
        line = re.sub(r"(\*\*|__|\*|`)", "", line)                # kalın/italik/kod
        if re.fullmatch(r"\s*(-{3,}|\*{3,}|_{3,})\s*", line):    # yatay çizgi
            line = ""
        lines.append(line.rstrip())
    return re.sub(r"\n{3,}", "\n\n", "\n".join(lines)).strip()


def split_pasted(text: str) -> list[str]:
    """Yapıştırılan cevabı ayraçlardan metinlere böler. Ayraç yoksa tamamı tek metin sayılır."""
    text = text.replace("\r\n", "\n")
    end = END_MARKER.search(text)
    if end:
        text = text[: end.start()]  # "### SON ###" sonrasındaki yorumları at
    if MARKER.search(text):
        parts = MARKER.split(text)[1:]  # ilk ayraçtan önceki giriş cümlesini at
    else:
        parts = [text]
    out = []
    for part in parts:
        clean = strip_markdown(part)
        if word_count(clean) >= MIN_SAMPLE_WORDS:
            out.append(clean)
    return out


def save_pasted(text: str, source: str) -> dict:
    if source not in SOURCES:
        raise ValueError(f"Bilinmeyen kaynak: {source}")
    kind, prefix = SOURCES[source]
    folder = KIND_DIRS[kind]
    folder.mkdir(parents=True, exist_ok=True)
    texts = split_pasted(text)
    saved = duplicate = 0
    for t in texts:
        digest = hashlib.sha1(t.encode("utf-8")).hexdigest()[:10]
        path = folder / f"{prefix}_{digest}.txt"
        if path.exists():
            duplicate += 1
            continue
        path.write_text(t, encoding="utf-8")
        saved += 1
    return {"found": len(texts), "saved": saved, "duplicate": duplicate, "kind": kind}


def sample_files() -> dict[str, list[Path]]:
    return {k: sorted(d.glob("*.txt")) for k, d in KIND_DIRS.items()}


def source_of(path: Path) -> str:
    return path.stem.split("_", 1)[0]


def data_summary() -> dict:
    out: dict = {}
    for kind, paths in sample_files().items():
        by_source: dict[str, int] = {}
        for p in paths:
            by_source[source_of(p)] = by_source.get(source_of(p), 0) + 1
        out[kind] = {"total": len(paths), "sources": dict(sorted(by_source.items(), key=lambda x: -x[1]))}
    return out


# ---------------------------------------------------------------- eğitim verisi

def load_samples() -> list[dict]:
    out = []
    for kind, paths in sample_files().items():
        for p in paths:
            out.append({"text": p.read_text(encoding="utf-8"), "kind": kind, "source": source_of(p), "path": p})
    return out


def segmenter(cfg: Config) -> Callable[[str], list[str]]:
    return lambda text: build_segments(text, cfg.min_segment_words, cfg.max_segment_words)


# ---------------------------------------------------------------- ikinci görüş (dil modeli)

def _lm_key(text: str, cfg: Config) -> str:
    h = hashlib.sha1(text.encode("utf-8"))
    h.update(f"|{cfg.lm_model}|{cfg.max_tokens}|{cfg.min_segment_words}|{cfg.max_segment_words}".encode())
    return h.hexdigest()


def lm_text_stats(lm: LMScorer, text: str, cfg: Config) -> LMStats:
    total = LMStats()
    for seg in build_segments(text, cfg.min_segment_words, cfg.max_segment_words):
        s = lm.stats(seg)
        if s:
            total += s
    return total


def compute_lm_stats(lm: LMScorer, samples: list[dict], cfg: Config,
                     on_progress: Callable[[int, int], None] | None = None) -> list[LMStats]:
    cache = json.loads(LM_CACHE_PATH.read_text(encoding="utf-8")) if LM_CACHE_PATH.exists() else {}
    out = []
    for i, s in enumerate(samples, 1):
        key = _lm_key(s["text"], cfg)
        if key not in cache:
            cache[key] = lm_text_stats(lm, s["text"], cfg).to_dict()
            if i % 25 == 0:
                LM_CACHE_PATH.write_text(json.dumps(cache), encoding="utf-8")
        out.append(LMStats(**cache[key]))
        if on_progress:
            on_progress(i, len(samples))
    LM_CACHE_PATH.write_text(json.dumps(cache), encoding="utf-8")
    return out


def evaluate_lm(samples: list[dict], stats: list[LMStats]) -> dict:
    """Dil modeli yöntemlerini karşılaştırır, en iyisini seçip eşikleri önerir (düşük skor = AI)."""
    pairs = [(s, st) for s, st in zip(samples, stats) if st.n]
    methods = {}
    for m in METHODS:
        h = [st.score(m) for s, st in pairs if s["kind"] == "human"]
        a = [st.score(m) for s, st in pairs if s["kind"] == "ai"]
        methods[m] = auroc(h, a)
    method = max(methods, key=methods.get)
    h = [st.score(method) for s, st in pairs if s["kind"] == "human"]
    a = [st.score(method) for s, st in pairs if s["kind"] == "ai"]
    th = choose_thresholds(h, a, higher_is_ai=False)
    per_source = {}
    for src in sorted({s["source"] for s, _ in pairs if s["kind"] == "ai"}):
        per_source[src] = auroc(h, [st.score(method) for s, st in pairs if s["source"] == src])
    return {"methods": methods, "method": method, "thresholds": th, "auroc": methods[method], "by_source": per_source}


# ---------------------------------------------------------------- arka plan işi (sunucu için)

class TrainingJob:
    def __init__(self):
        self.lock = threading.Lock()
        self.state = {"state": "idle", "step": "", "progress": 0.0, "report": None, "error": None}

    def start(self, cfg: Config, lm: LMScorer | None, on_done: Callable[[Classifier, dict | None], None]) -> bool:
        with self.lock:
            if self.state["state"] == "running":
                return False
            self.state = {"state": "running", "step": "Hazırlanıyor", "progress": 0.0, "report": None, "error": None}
        threading.Thread(target=self._run, args=(cfg, lm, on_done), daemon=True).start()
        return True

    def _say(self, step: str, progress: float) -> None:
        self.state.update(step=step, progress=round(progress, 3))

    def _run(self, cfg: Config, lm: LMScorer | None, on_done) -> None:
        try:
            samples = load_samples()
            scale = 0.6 if lm else 1.0
            clf, report = train(samples, segmenter(cfg), lambda m, p: self._say(m, p * scale))
            lm_report = None
            if lm:
                stats = compute_lm_stats(
                    lm, samples, cfg, lambda d, t: self._say(f"İkinci görüş skorlanıyor {d}/{t}", 0.6 + 0.4 * d / t)
                )
                lm_report = evaluate_lm(samples, stats)
            on_done(clf, lm_report)
            self.state.update(state="done", step="Bitti", progress=1.0,
                              report={"classifier": report, "lm": lm_report})
        except Exception as exc:  # noqa: BLE001
            import traceback
            traceback.print_exc()
            self.state.update(state="error", error=str(exc))
