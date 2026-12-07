"""Tek modelli skorlama yöntemlerini farklı dil modelleriyle karşılaştırır.

Kullanım (sunucu GPU'yu tutuyorsa önce kapat):
    .venv\\Scripts\\python tools/compare_models.py                       # varsayılan aday listesi
    .venv\\Scripts\\python tools/compare_models.py Qwen/Qwen3-8B-Base    # tek model

Her model için data/human ve data/ai altındaki bütün örnekler skorlanır. Sonuçlar
data/.model_compare/<model>.json'da saklanır; tekrar çalıştırınca yalnızca yeni metinler hesaplanır.

Yöntemler (hepsinde DÜŞÜK skor = yapay zekâya benziyor):
    perplexity     token başına ortalama -log p
    fastdetect     Fast-DetectGPT (Bao ve ark., 2024), analitik sürüm, işareti ters çevrilmiş:
                   -(Σ log p(x) - Σ E[log p]) / sqrt(Σ Var[log p])
    nll_entropy    Σ -log p / Σ entropi (tek modelli Binoculars benzeri oran)
"""

from __future__ import annotations

import gc
import hashlib
import json
import math
import random
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig  # noqa: E402

from app.analysis import build_segments  # noqa: E402
from app.calibration import sample_files, source_of  # noqa: E402
from app.metrics import auroc  # noqa: E402

OUT = ROOT / "data" / ".model_compare"
MAX_TOKENS, CHUNK = 512, 128
MIN_W, MAX_W = 40, 160

# (model, yükleme biçimi). Yeni bir aday denemek için: python tools/compare_models.py <hf-model-adı>
# 2026-12-07 ölçümü (730 metin, perplexity AUROC): Turkish-Gemma-9b 0,870 · turkish-gpt2-large 0,785 (fastdetect)
# · Qwen3-4B-Base 0,784 · Turkish-Llama-8b 0,774 · Qwen3-1.7B-Base 0,761. Kazanan dışındakiler diskten silindi.
CANDIDATES = [
    ("ytu-ce-cosmos/Turkish-Gemma-9b-v0.1", "4bit"),
]

METHODS = {
    "perplexity": lambda s: s["nll"] / s["n"],
    "fastdetect": lambda s: (s["nll"] - s["ent"]) / math.sqrt(max(s["var"], 1e-9)),
    "nll_entropy": lambda s: s["nll"] / s["ent"],
}


def load(name: str, mode: str):
    tok = AutoTokenizer.from_pretrained(name)
    kwargs = {"dtype": torch.bfloat16}
    if mode == "4bit":
        kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.bfloat16
        )
        kwargs["device_map"] = "cuda"
        model = AutoModelForCausalLM.from_pretrained(name, **kwargs)
    else:
        model = AutoModelForCausalLM.from_pretrained(name, **kwargs).to("cuda")
    return tok, model.eval()


@torch.inference_mode()
def segment_stats(tok, model, text: str) -> dict | None:
    # BOS ekle (Llama/Gemma için şart; Qwen ve GPT-2 zaten eklemez)
    ids = tok(text, return_tensors="pt", truncation=True, max_length=MAX_TOKENS).input_ids.to("cuda")
    if ids.shape[1] < 3:
        return None
    logits = model(ids).logits[0, :-1]
    targets = ids[0, 1:]
    acc = torch.zeros(3, dtype=torch.float64, device="cuda")
    for start in range(0, targets.numel(), CHUNK):
        sl = slice(start, start + CHUNK)
        logp = F.log_softmax(logits[sl].float(), dim=-1)
        p = logp.exp()
        mu = (p * logp).sum(-1)                       # E[log p]  (= -entropi)
        var = (p * logp.square()).sum(-1) - mu.square()
        acc[0] -= logp.gather(-1, targets[sl].unsqueeze(-1)).sum()
        acc[1] -= mu.sum()
        acc[2] += var.sum()
        del logp, p, mu, var
    nll, ent, var = acc.tolist()
    return {"nll": nll, "ent": ent, "var": var, "n": int(targets.numel())}


def text_stats(tok, model, text: str) -> dict:
    total = {"nll": 0.0, "ent": 0.0, "var": 0.0, "n": 0}
    for seg in build_segments(text, MIN_W, MAX_W):
        s = segment_stats(tok, model, seg)
        if s:
            for k in total:
                total[k] += s[k]
    return total


def score_model(name: str, mode: str) -> dict[str, dict]:
    OUT.mkdir(parents=True, exist_ok=True)
    cache_path = OUT / (name.replace("/", "__") + ".json")
    cache = json.loads(cache_path.read_text(encoding="utf-8")) if cache_path.exists() else {}
    files = [(kind, p) for kind, paths in sample_files().items() for p in paths]
    todo = [(k, p) for k, p in files if hashlib.sha1(p.read_bytes()).hexdigest() not in cache]
    if todo:
        print(f"  yükleniyor ({mode})…", flush=True)
        tok, model = load(name, mode)
        t0 = time.time()
        for i, (kind, p) in enumerate(todo, 1):
            cache[hashlib.sha1(p.read_bytes()).hexdigest()] = text_stats(tok, model, p.read_text(encoding="utf-8"))
            if i % 25 == 0 or i == len(todo):
                print(f"  {i}/{len(todo)}  ({(time.time() - t0) / i:.2f} sn/metin)", flush=True)
        cache_path.write_text(json.dumps(cache), encoding="utf-8")
        print(f"  GPU belleği (tepe): {torch.cuda.max_memory_allocated() / 1e9:.1f} GB", flush=True)
        del model, tok
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
    out = {}
    for kind, p in files:
        st = cache[hashlib.sha1(p.read_bytes()).hexdigest()]
        if st["n"]:
            out[str(p)] = {**st, "kind": kind, "source": source_of(p)}
    return out


def evaluate(stats: dict[str, dict], method: str) -> dict:
    f = METHODS[method]
    human = sorted(f(s) for s in stats.values() if s["kind"] == "human")
    ai = sorted(f(s) for s in stats.values() if s["kind"] == "ai")
    au = auroc(human, ai)
    # Bootstrap ile %90 güven aralığı
    rng = random.Random(0)
    boots = []
    for _ in range(300):
        h = [rng.choice(human) for _ in human]
        a = [rng.choice(ai) for _ in ai]
        boots.append(auroc(h, a))
    boots.sort()
    # %1 yanlış alarm sınırında yakalanan AI oranı
    th = human[max(0, math.floor(0.01 * len(human)))]
    tpr = sum(a < th for a in ai) / len(ai)
    # Her AI kaynağı için ayrı AUROC (insan metinlerine karşı)
    per_source = {}
    for src in sorted({s["source"] for s in stats.values() if s["kind"] == "ai"}):
        vals = [f(s) for s in stats.values() if s["kind"] == "ai" and s["source"] == src]
        per_source[src] = auroc(human, vals)
    return {"auroc": au, "lo": boots[15], "hi": boots[284], "tpr_at_1fpr": tpr, "per_source": per_source}


def main() -> None:
    wanted = sys.argv[1:]
    cands = [(n, m) for n, m in CANDIDATES if not wanted or n in wanted]
    for n in wanted:
        if n not in dict(CANDIDATES):
            cands.append((n, "4bit"))
    rows = []
    for name, mode in cands:
        print(f"\n=== {name}", flush=True)
        try:
            stats = score_model(name, mode)
        except Exception as exc:  # noqa: BLE001
            print(f"  HATA: {exc}", flush=True)
            continue
        for method in METHODS:
            rows.append((name, method, evaluate(stats, method)))

    print("\n\n=== SONUÇ (AUROC [%90 güven aralığı] · %1 yanlış alarmda yakalanan AI · kaynak bazında AUROC) ===")
    for name, method, r in sorted(rows, key=lambda x: -x[2]["auroc"]):
        src = "  ".join(f"{k}={v:.3f}" for k, v in r["per_source"].items())
        print(f"{name:40s} {method:12s} {r['auroc']:.3f} [{r['lo']:.3f}–{r['hi']:.3f}]   %{r['tpr_at_1fpr'] * 100:3.0f}   {src}")


if __name__ == "__main__":
    main()
