"""Modeli eğit (komut satırı sürümü). Arayüzdeki "Modeli eğit" butonu da aynı işi yapar.

Kullanım:
    .venv\\Scripts\\python calibrate.py           # sınıflandırıcı + ikinci görüş (GPU)
    .venv\\Scripts\\python calibrate.py --no-lm   # yalnızca sınıflandırıcı (CPU, hızlı)

Sunucu açıkken GPU'yu tutuyor olabilir; --no-lm ile çalıştır ya da sunucuyu kapat.
"""

from __future__ import annotations

import argparse

from app.calibration import compute_lm_stats, data_summary, evaluate_lm, load_samples, segmenter
from app.classifier import train
from app.config import load_config, save_config
from app.lm import LMScorer


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-lm", action="store_true", help="İkinci görüş modelini atla")
    args = ap.parse_args()

    cfg = load_config()
    print("Veri:", data_summary())
    samples = load_samples()

    clf, r = train(samples, segmenter(cfg), lambda m, p: print(f"  [{p * 100:3.0f}%] {m}"))
    clf.save()
    print(f"\n=== Sınıflandırıcı (çapraz doğrulama) ===\nAUROC: {r['auroc']:.3f}")
    th = r["thresholds"]["doc"]
    print(f"Eşikler: AI ≥ {th['ai']:.3f}, insan < {th['human']:.3f}   "
          f"(%1 yanlış alarmda yakalanan AI: %{th['caught_at_threshold'] * 100:.0f})")
    print("Kaynaklara göre (AI / belirsiz / insan):")
    for src, d in r["by_source"].items():
        au = f"  AUROC {d['auroc']:.3f}" if d["auroc"] is not None else ""
        print(f"  {d['kind']:5s} {src:8s} n={d['n']:4d}   {d['ai']:4d} / {d['mixed']:4d} / {d['human']:4d}{au}")
    if r["unseen_source_auroc"]:
        print("Hiç görmediği kaynakta AUROC:", {k: round(v, 3) for k, v in r["unseen_source_auroc"].items()})

    if not args.no_lm and cfg.lm_model:
        lm = LMScorer(cfg.lm_model, cfg.lm_quant, cfg.max_tokens, on_status=print)
        stats = compute_lm_stats(lm, samples, cfg, lambda d, t: print(f"\r  {d}/{t}", end="", flush=True))
        lr = evaluate_lm(samples, stats)
        print(f"\n\n=== İkinci görüş: {cfg.lm_model} ===")
        print("Yöntemler:", {k: round(v, 3) for k, v in lr["methods"].items()}, "→", lr["method"])
        print("Kaynaklara göre AUROC:", {k: round(v, 3) for k, v in lr["by_source"].items()})
        cfg.lm_method = lr["method"]
        cfg.lm_threshold_ai = round(lr["thresholds"]["ai"], 4)
        cfg.lm_threshold_human = round(lr["thresholds"]["human"], 4)
        save_config(cfg)
        clf.meta["lm"] = lr
        clf.save()
        print("config.json güncellendi.")


if __name__ == "__main__":
    main()
