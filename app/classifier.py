"""Ana motor: etiketli örneklerle eğitilen sınıflandırıcı (karakter n-gram TF-IDF + lojistik regresyon).

CPU'da çalışır, milisaniyeler sürer. Skor = 0..1 arası "AI skoru" (yüksek = yapay zekâya benziyor).
Bu bir kalibre edilmiş olasılık değil, sıralama skorudur; karar eşikleri çapraz doğrulamayla seçilir.

Neden karakter n-gram? Türkçe sondan eklemeli bir dil; "-ımız", "özellikle", "önemli" gibi parçalar
kelime bölmeden yakalanır. Testlerde hiç görmediği bir AI modelini (Gemini) bile 0,97 AUROC ile ayırdı.
"""

from __future__ import annotations

import json
import re
import time
from pathlib import Path
from typing import Callable

import joblib
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold

from .metrics import auroc, choose_thresholds, classify

MODEL_DIR = Path(__file__).resolve().parent.parent / "models"
MODEL_PATH = MODEL_DIR / "classifier.joblib"
META_PATH = MODEL_DIR / "classifier.json"


def normalize(text: str) -> str:
    """Biçim izlerini siler ki model içerik/üslup öğrensin, biçim değil.
    (Vikipedi'deki parantez ve rakamlar, PDF'ten gelen satır yapısı vb.)"""
    text = re.sub(r"\([^)]{0,200}\)", " ", text)
    text = re.sub(r"\d+", "0", text)
    text = re.sub(r"[\"“”'’`]", "", text)
    return re.sub(r"\s+", " ", text).strip()


def _new_model() -> tuple[TfidfVectorizer, LogisticRegression]:
    vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), min_df=2, sublinear_tf=True, max_features=200_000)
    clf = LogisticRegression(C=10, max_iter=3000, class_weight="balanced")
    return vec, clf


class Classifier:
    def __init__(self, vec: TfidfVectorizer, clf: LogisticRegression, meta: dict):
        self.vec, self.clf, self.meta = vec, clf, meta

    @property
    def doc_th(self) -> dict:
        return self.meta["thresholds"]["doc"]

    @property
    def seg_th(self) -> dict:
        return self.meta["thresholds"]["segment"]

    def predict(self, texts: list[str]) -> list[float]:
        if not texts:
            return []
        X = self.vec.transform([normalize(t) for t in texts])
        return self.clf.predict_proba(X)[:, 1].tolist()

    def save(self) -> None:
        MODEL_DIR.mkdir(parents=True, exist_ok=True)
        joblib.dump({"vec": self.vec, "clf": self.clf}, MODEL_PATH)
        META_PATH.write_text(json.dumps(self.meta, ensure_ascii=False, indent=1), encoding="utf-8")

    @classmethod
    def load(cls) -> "Classifier | None":
        if not (MODEL_PATH.exists() and META_PATH.exists()):
            return None
        obj = joblib.load(MODEL_PATH)
        return cls(obj["vec"], obj["clf"], json.loads(META_PATH.read_text(encoding="utf-8")))


def _fit(texts: list[str], y: np.ndarray):
    vec, clf = _new_model()
    clf.fit(vec.fit_transform([normalize(t) for t in texts]), y)
    return vec, clf


def _predict(vec, clf, texts: list[str]) -> np.ndarray:
    return clf.predict_proba(vec.transform([normalize(t) for t in texts]))[:, 1]


def train(
    samples: list[dict],
    segmenter: Callable[[str], list[str]],
    on_progress: Callable[[str, float], None] | None = None,
) -> tuple[Classifier, dict]:
    """samples: [{"text", "kind": "human"|"ai", "source"}].
    1) 5 katlı çapraz doğrulama: her metin, onu hiç görmemiş bir modelle skorlanır (dürüst ölçüm + eşikler)
    2) Görülmemiş kaynak testi: her AI kaynağı eğitimden çıkarılıp sadece onunla test edilir
    3) Son model bütün veriyle eğitilir."""
    say = on_progress or (lambda msg, p: None)
    t0 = time.time()
    texts = [s["text"] for s in samples]
    y = np.array([1 if s["kind"] == "ai" else 0 for s in samples])
    src = np.array([s["source"] for s in samples])
    ai_sources = sorted(set(src[y == 1]))
    if (y == 1).sum() < 10 or (y == 0).sum() < 10:
        raise ValueError("Eğitim için her sınıftan en az 10 örnek gerekli.")

    # 1) Çapraz doğrulama: metin ve bölüm düzeyinde dışarıda-kalan skorlar
    doc_p = np.zeros(len(y))
    seg_p: list[tuple[int, float]] = []
    folds = list(StratifiedKFold(5, shuffle=True, random_state=0).split(texts, src))
    for k, (tr, te) in enumerate(folds):
        say(f"Çapraz doğrulama {k + 1}/5", 0.05 + 0.13 * k)
        vec, clf = _fit([texts[i] for i in tr], y[tr])
        doc_p[te] = _predict(vec, clf, [texts[i] for i in te])
        for i in te:
            segs = segmenter(texts[i])
            if segs:
                for p in _predict(vec, clf, segs):
                    seg_p.append((i, float(p)))

    human_doc, ai_doc = doc_p[y == 0].tolist(), doc_p[y == 1].tolist()
    seg_h = [p for i, p in seg_p if y[i] == 0]
    seg_a = [p for i, p in seg_p if y[i] == 1]
    th_doc = choose_thresholds(human_doc, ai_doc, higher_is_ai=True)
    th_seg = choose_thresholds(seg_h, seg_a, higher_is_ai=True)

    by_source = {}
    for s in sorted(set(src)):
        m = src == s
        labels = [classify(float(p), th_doc, True) for p in doc_p[m]]
        kind = "ai" if y[m][0] == 1 else "human"
        by_source[s] = {
            "kind": kind, "n": int(m.sum()),
            "ai": labels.count("ai"), "mixed": labels.count("mixed"), "human": labels.count("human"),
            "auroc": auroc(human_doc, doc_p[m].tolist(), higher_is_ai=True) if kind == "ai" else None,
        }

    # 2) Görülmemiş kaynak testi
    unseen = {}
    if len(ai_sources) >= 2:
        h_idx = np.where(y == 0)[0]
        h_tr, h_te = next(StratifiedKFold(5, shuffle=True, random_state=1).split(h_idx, src[h_idx]))
        for j, held in enumerate(ai_sources):
            say(f"Görülmemiş kaynak testi: {held}", 0.7 + 0.2 * j / len(ai_sources))
            tr = np.concatenate([h_idx[h_tr], np.where((y == 1) & (src != held))[0]])
            vec, clf = _fit([texts[i] for i in tr], y[tr])
            ph = _predict(vec, clf, [texts[i] for i in h_idx[h_te]]).tolist()
            pa = _predict(vec, clf, [texts[i] for i in np.where(src == held)[0]]).tolist()
            unseen[held] = auroc(ph, pa, higher_is_ai=True)

    # 3) Son model
    say("Son model eğitiliyor", 0.92)
    vec, clf = _fit(texts, y)
    meta = {
        "trained_at": time.strftime("%Y-%m-%d %H:%M"),
        "n_human": int((y == 0).sum()), "n_ai": int((y == 1).sum()),
        "thresholds": {"doc": th_doc, "segment": th_seg},
        "auroc": auroc(human_doc, ai_doc, higher_is_ai=True),
        "by_source": by_source,
        "unseen_source_auroc": unseen,
        "train_seconds": round(time.time() - t0, 1),
        # dağılım grafiği için dışarıda-kalan skorlar
        "scores": {"human": [round(v, 4) for v in sorted(human_doc)], "ai": [round(v, 4) for v in sorted(ai_doc)]},
    }
    return Classifier(vec, clf, meta), meta
