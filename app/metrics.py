"""Sınıflandırıcı ve dil modeli skorları için ortak ölçüm ve eşik fonksiyonları."""

from __future__ import annotations

import math


def auroc(human: list[float], ai: list[float], higher_is_ai: bool = False) -> float:
    """Rastgele bir AI metninin rastgele bir insan metninden 'daha AI' skor alma olasılığı.
    0,5 = yazı tura, 1,0 = kusursuz ayrım."""
    if not human or not ai:
        return float("nan")
    if higher_is_ai:
        human, ai = [-v for v in human], [-v for v in ai]
    # Mann-Whitney U: insan skorlarının AI skorlarından büyük olma oranı
    pairs = sorted([(v, 0) for v in ai] + [(v, 1) for v in human])
    rank_sum, i = 0.0, 0
    while i < len(pairs):
        j = i
        while j < len(pairs) and pairs[j][0] == pairs[i][0]:
            j += 1
        rank_sum += (i + j + 1) / 2 * sum(1 for k in range(i, j) if pairs[k][1] == 1)
        i = j
    n_h, n_a = len(human), len(ai)
    return (rank_sum - n_h * (n_h + 1) / 2) / (n_h * n_a)


def choose_thresholds(human: list[float], ai: list[float], higher_is_ai: bool, fpr: float = 0.01) -> dict:
    """İki eşik seçer:
    - ai:    insan metinlerinin en fazla `fpr` kadarına "AI" denecek sınır (yanlış alarm sınırı)
    - human: dengeli doğruluğu en yüksek tek eşik
    Arası "belirsiz" bölgedir."""
    sign = 1 if higher_is_ai else -1
    h = sorted(sign * v for v in human)   # artık her durumda "büyük = AI"
    a = sorted(sign * v for v in ai)
    idx = min(len(h) - 1, max(0, math.ceil((1 - fpr) * len(h)) - 1))
    th_ai = h[idx] + 1e-6

    best_t, best_bal = th_ai, 0.0
    cands = sorted(set(h + a))
    for lo, hi in zip(cands, cands[1:]):
        t = (lo + hi) / 2
        bal = (sum(x < t for x in h) / len(h) + sum(x >= t for x in a) / len(a)) / 2
        if bal > best_bal:
            best_t, best_bal = t, bal
    th_human = min(best_t, th_ai)
    caught = sum(x >= th_ai for x in a) / len(a)
    false_alarm = sum(x >= th_ai for x in h) / len(h)
    return {
        "ai": sign * th_ai,
        "human": sign * th_human,
        "balanced_accuracy": best_bal,
        "caught_at_threshold": caught,
        "false_alarm_at_threshold": false_alarm,
    }


def classify(score: float | None, th: dict, higher_is_ai: bool) -> str:
    if score is None or (isinstance(score, float) and math.isnan(score)):
        return "short"
    s, ai, hu = (score, th["ai"], th["human"]) if higher_is_ai else (-score, -th["ai"], -th["human"])
    if s >= ai:
        return "ai"
    if s >= hu:
        return "mixed"
    return "human"
