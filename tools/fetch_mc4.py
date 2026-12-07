"""mC4'ün Türkçe kısmından (2019–2020 web taraması, ChatGPT öncesi) insan metni seçer -> data/human/web_*.txt

Kullanım:
    python tools/fetch_mc4.py --count 300 [--shard 0]

Vikipedi ve haber dışındaki türler (blog, forum, kişisel yazı, yorum) için. Menü/spam/alışveriş
sayfaları basit kurallarla elenir; bir siteden en fazla 2 metin alınır. Sonuçlar elle de göz gezdirilmeli.
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import random
import re
from pathlib import Path
from urllib.parse import urlparse

from huggingface_hub import hf_hub_download

OUT = Path(__file__).resolve().parent.parent / "data" / "human"
SPAM = re.compile(
    r"sepet|kargo|fiyat|indirim|kampanya|ücretsiz|satın al|sipariş|bahis|casino|escort|porno|sex|"
    r"çerez|cookie|whatsapp|\+90|http|www\.|©|tıkla|abone ol|yorum yap|üye ol|şifre|kredi|"
    r"\bTL\b|iddaa|bonus|lisans|indir\b|download|apk|hack|hileli",
    re.IGNORECASE,
)
FIRST_PERSON = re.compile(r"\b(ben|bence|benim|bana|beni|biz|bizim)\b|\w+(ım|im|um|üm|ıyorum|iyorum|uyorum|üyorum)\b", re.IGNORECASE)
TURKISH = re.compile(r"[çğıöşüÇĞİÖŞÜ]")


SENTENCE_END = re.compile(r"[.!?…\"”)]$")


def clean(text: str) -> str:
    """Yalnızca cümle noktalamasıyla biten, yeterince uzun satırları tutar (başlık/menü kırıntıları gider)."""
    lines = [l.strip() for l in text.split("\n")]
    keep = [l for l in lines if len(l.split()) >= 10 and SENTENCE_END.search(l) and not re.match(r"^\d+[.)]", l)]
    return "\n\n".join(keep)


def good(text: str) -> bool:
    words = text.split()
    if not 150 <= len(words) <= 400:
        return False
    if SPAM.search(text) or "»" in text or "|" in text:
        return False
    letters = [c for c in text if c.isalpha()]
    if sum(c.isupper() for c in letters) / len(letters) > 0.06:  # manşet yığınları
        return False
    if sum(c.isdigit() for c in text) / len(text) > 0.012:
        return False
    if len(TURKISH.findall(text)) / len(text) < 0.02:
        return False
    if text.count("?") > 8 or text.count("!") > 6:
        return False
    if len(set(w.lower() for w in words)) / len(words) < 0.5:  # tekrar eden şablon metin
        return False
    # SEO: aynı 3 kelimelik öbek 3+ kez geçiyorsa
    grams = [" ".join(words[i:i + 3]).lower() for i in range(len(words) - 2)]
    if grams and max(grams.count(g) for g in set(grams)) >= 3:
        return False
    return True


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--count", type=int, default=300)
    ap.add_argument("--shard", type=int, default=0)
    args = ap.parse_args()

    path = hf_hub_download("allenai/c4", f"multilingual/c4-tr.tfrecord-{args.shard:05d}-of-01024.json.gz", repo_type="dataset")
    personal, general = [], []
    per_domain: dict[str, int] = {}
    with gzip.open(path, "rt", encoding="utf-8") as f:
        for line in f:
            doc = json.loads(line)
            text = clean(doc["text"])
            if not good(text):
                continue
            domain = urlparse(doc["url"]).netloc
            if per_domain.get(domain, 0) >= 2:
                continue
            per_domain[domain] = per_domain.get(domain, 0) + 1
            (personal if len(FIRST_PERSON.findall(text)) >= 4 else general).append(text)

    rng = random.Random(args.shard)
    rng.shuffle(personal)
    rng.shuffle(general)
    half = args.count // 2
    chosen = personal[:half] + general[: args.count - min(half, len(personal))]
    OUT.mkdir(parents=True, exist_ok=True)
    saved = 0
    for text in chosen:
        text = "\n\n".join(l.strip() for l in text.split("\n") if l.strip())
        p = OUT / f"web_{hashlib.sha1(text.encode()).hexdigest()[:10]}.txt"
        if not p.exists():
            p.write_text(text, encoding="utf-8")
            saved += 1
    print(f"uygun: kişisel {len(personal)}, genel {len(general)} · kaydedilen {saved}")


if __name__ == "__main__":
    main()
