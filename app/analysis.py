"""Metni bölümlere ayırır, her bölümü skorlar ve genel sonucu çıkarır.

Ana karar sınıflandırıcıdan gelir (AI skoru 0..1, yüksek = yapay zekâ).
İkinci görüş (Türkçe dil modeli) varsa ayrıca hesaplanır ve yanında gösterilir; karara karışmaz.
"""

from __future__ import annotations

import math
import re
import time
from typing import TYPE_CHECKING

from .config import Config
from .metrics import classify

if TYPE_CHECKING:
    from .classifier import Classifier
    from .lm import LMScorer

# Cümle sonu: . ! ? … işaretinden sonra boşluk ve büyük harf / rakam / tırnak
SENTENCE_SPLIT = re.compile(r"(?<=[.!?…])\s+(?=[\"“'(\[]?[A-ZÇĞİÖŞÜ0-9])")

LABEL_TEXT = {
    "ai": "Muhtemelen yapay zekâ",
    "mixed": "Belirsiz",
    "human": "Muhtemelen insan",
    "partial": "Kısmen yapay zekâ",
    "suspect": "Bazı bölümler şüpheli",
    "short": "Değerlendirmek için kısa",
}

# Genel sonuç "insan" ya da "belirsiz" olsa bile kelimelerin bu kadarı AI işaretli bölümlerdeyse "kısmen yapay zekâ"
PARTIAL_AI_SHARE = 0.2
# Genel sonuç "insan" olsa bile kelimelerin bu kadarı AI ya da belirsiz bölümlerdeyse "şüpheli"
SUSPECT_SHARE = 0.3
# Bu kelime sayısının altındaki metinlerde sonuç güvenilir sayılmaz
MIN_RELIABLE_WORDS = 80


def word_count(text: str) -> int:
    return len(text.split())


def split_paragraphs(text: str) -> list[str]:
    paragraphs = []
    for line in re.split(r"\n+", text):
        line = re.sub(r"[ \t ]+", " ", line).strip()
        if line:
            paragraphs.append(line)
    return paragraphs


def _split_long(paragraph: str, max_words: int) -> list[str]:
    """Çok uzun paragrafı cümle sınırlarından parçalar."""
    if word_count(paragraph) <= max_words:
        return [paragraph]
    pieces, current, n = [], [], 0
    for sentence in SENTENCE_SPLIT.split(paragraph):
        w = word_count(sentence)
        if current and n + w > max_words:
            pieces.append(" ".join(current))
            current, n = [], 0
        current.append(sentence)
        n += w
    if current:
        pieces.append(" ".join(current))
    return pieces


def build_segments(text: str, min_words: int, max_words: int) -> list[str]:
    """Paragrafları, her biri min_words..~max_words kelime olacak bölümlere dönüştürür.
    Kısa paragraflar (başlıklar vb.) bir sonrakiyle birleştirilir. Bölüm içinde paragraflar '\\n' ile ayrılır."""
    pieces: list[str] = []
    for p in split_paragraphs(text):
        pieces.extend(_split_long(p, max_words))

    segments: list[str] = []
    current: list[str] = []
    n = 0
    for piece in pieces:
        w = word_count(piece)
        if current and n + w > max_words and n >= min_words // 2:
            segments.append("\n".join(current))
            current, n = [], 0
        current.append(piece)
        n += w
        if n >= min_words:
            segments.append("\n".join(current))
            current, n = [], 0
    if current:
        if segments and n < min_words:
            segments[-1] += "\n" + "\n".join(current)
        else:
            segments.append("\n".join(current))
    return segments


def _round(v: float | None, d: int = 4) -> float | None:
    return None if v is None or math.isnan(v) else round(v, d)


def analyze_text(text: str, clf: "Classifier", lm: "LMScorer | None", cfg: Config) -> dict:
    started = time.perf_counter()
    segments = build_segments(text, cfg.min_segment_words, cfg.max_segment_words)
    if not segments:
        raise ValueError("Metin boş görünüyor.")

    # Ana motor: sınıflandırıcı
    seg_scores = clf.predict(segments)
    doc_score = clf.predict([text])[0]

    # İkinci görüş: dil modeli
    lm_on = lm is not None and cfg.lm_threshold_ai != cfg.lm_threshold_human
    lm_th = {"ai": cfg.lm_threshold_ai, "human": cfg.lm_threshold_human}
    lm_total = None

    out_segments = []
    for seg, score in zip(segments, seg_scores):
        words = word_count(seg)
        label = classify(score, clf.seg_th, higher_is_ai=True) if words >= cfg.min_segment_words // 2 else "short"
        item = {"text": seg, "words": words, "score": _round(score), "label": label, "lm_score": None, "lm_label": None}
        if lm_on:
            st = lm.stats(seg)
            if st:
                lm_total = st if lm_total is None else (lm_total.__iadd__(st))
                ls = st.score(cfg.lm_method)
                item["lm_score"] = _round(ls)
                item["lm_label"] = classify(ls, lm_th, higher_is_ai=False) if label != "short" else "short"
        out_segments.append(item)

    total_words = word_count(text)
    seg_words = max(1, sum(s["words"] for s in out_segments))
    ai_share = sum(s["words"] for s in out_segments if s["label"] == "ai") / seg_words
    suspect_share = sum(s["words"] for s in out_segments if s["label"] in ("ai", "mixed")) / seg_words

    overall_label = classify(doc_score, clf.doc_th, higher_is_ai=True)
    if overall_label in ("human", "mixed") and ai_share >= PARTIAL_AI_SHARE:
        overall_label = "partial"
    elif overall_label == "human" and suspect_share >= SUSPECT_SHARE:
        overall_label = "suspect"

    counts = {"ai": 0, "mixed": 0, "human": 0, "short": 0}
    for s in out_segments:
        counts[s["label"]] += 1

    second = {"available": False}
    if lm_on and lm_total is not None:
        ls = lm_total.score(cfg.lm_method)
        lab = classify(ls, lm_th, higher_is_ai=False)
        second = {
            "available": True,
            "model": cfg.lm_model.split("/")[-1],
            "method": cfg.lm_method,
            "score": _round(ls),
            "label": lab,
            "label_text": LABEL_TEXT[lab],
            "thresholds": lm_th,
        }
    elif lm is not None:
        second = {"available": False, "reason": "İkinci görüş henüz kalibre edilmedi. Veri sayfasından modeli eğit."}

    return {
        "overall": {
            "score": _round(doc_score),
            "label": overall_label,
            "label_text": LABEL_TEXT[overall_label],
            "words": total_words,
            "reliable": total_words >= MIN_RELIABLE_WORDS,
            "ai_share": round(ai_share, 3),
            "suspect_share": round(suspect_share, 3),
        },
        "thresholds": {"segment": clf.seg_th, "doc": clf.doc_th},
        "second_opinion": second,
        "segments": out_segments,
        "counts": counts,
        "elapsed_ms": round((time.perf_counter() - started) * 1000),
    }
