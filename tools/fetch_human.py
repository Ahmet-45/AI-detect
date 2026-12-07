"""Türkçe Vikipedi ve Vikihaber'den insan yazımı örnek metin indirir -> data/human/

Kullanım:
    python tools/fetch_human.py --wiki 200 --news 60

- Vikipedi: rastgele seçilen, yeterince uzun (>= 8 KB) maddeler.
- Vikihaber: rastgele haberler (farklı bir yazı türü olsun diye).
Zaten indirilmiş sayfalar atlanır; script istediğin kadar tekrar çalıştırılabilir.

Not: Vikipedi metinleri dil modellerinin eğitim verisinde de bulunur ve son yıllarda
bazı maddelere yapay zekâ ile yazılmış eklemeler girmiş olabilir. Kendi yazıların en temiz örnektir.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

OUT = Path(__file__).resolve().parent.parent / "data" / "human"
UA = "iz-ai-detect-sample-fetcher/0.2 (personal research project)"
STOP_SECTIONS = ("kaynakça", "kaynaklar", "dış bağlantılar", "ayrıca bakınız", "notlar", "dipnotlar", "kaynak")
MIN_WORDS, MAX_WORDS = 120, 320


def api(host: str, **params) -> dict:
    params.update(format="json", formatversion=2, maxlag=5)
    url = f"https://{host}/w/api.php?{urllib.parse.urlencode(params)}"
    for attempt in range(6):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": UA})
            with urllib.request.urlopen(req, timeout=30) as r:
                data = json.load(r)
            if "error" in data and data["error"].get("code") == "maxlag":
                raise urllib.error.HTTPError(url, 503, "maxlag", None, None)
            return data
        except urllib.error.HTTPError as exc:
            if exc.code in (429, 503):
                wait = 10 * (attempt + 1)
                print(f"  hız sınırı ({exc.code}), {wait} sn bekleniyor…", flush=True)
                time.sleep(wait)
                continue
            raise
    raise RuntimeError("Çok fazla deneme")


def clean(extract: str) -> str:
    """Başlıkları, listeleri ve kaynakça bölümünü atar; MIN..MAX kelime arası metin döndürür."""
    out, n = [], 0
    for line in extract.split("\n"):
        line = line.strip()
        if not line:
            continue
        if line.startswith("="):
            if line.strip("= ").lower() in STOP_SECTIONS:
                break
            continue
        if len(line.split()) < 15:  # liste maddeleri, tablo kırıntıları
            continue
        out.append(line)
        n += len(line.split())
        if n >= MAX_WORDS:
            break
    return "\n\n".join(out) if n >= MIN_WORDS else ""


def random_titles(host: str, count: int, min_bytes: int) -> list[tuple[int, str]]:
    data = api(host, action="query", generator="random", grnnamespace=0, grnlimit=50, prop="info")
    pages = data.get("query", {}).get("pages", [])
    return [(p["pageid"], p["title"]) for p in pages if p.get("length", 0) >= min_bytes][:count]


def fetch_extract(host: str, pageid: int) -> str:
    data = api(host, action="query", prop="extracts", explaintext=1, pageids=pageid)
    return data["query"]["pages"][0].get("extract", "")


def collect(host: str, prefix: str, target: int, min_bytes: int) -> None:
    have = len(list(OUT.glob(f"{prefix}_*.txt")))
    print(f"[{prefix}] mevcut {have}, hedef {target}", flush=True)
    misses = 0
    while have < target and misses < 40:
        for pageid, title in random_titles(host, 50, min_bytes):
            if have >= target:
                break
            path = OUT / f"{prefix}_{pageid}.txt"
            if path.exists():
                continue
            time.sleep(1.5 + random.random())
            text = clean(fetch_extract(host, pageid))
            if not text:
                misses += 1
                continue
            path.write_text(text, encoding="utf-8")
            have += 1
            misses = 0
            print(f"[{prefix}] {have}/{target}  {title}  ({len(text.split())} kelime)", flush=True)
        time.sleep(2)
    print(f"[{prefix}] bitti: {have}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--wiki", type=int, default=200, help="Hedef Vikipedi örnek sayısı")
    ap.add_argument("--news", type=int, default=60, help="Hedef Vikihaber örnek sayısı")
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    try:
        collect("tr.wikinews.org", "haber", args.news, 1500)
    except Exception as exc:  # noqa: BLE001
        print(f"Vikihaber atlandı: {exc}", file=sys.stderr, flush=True)
    collect("tr.wikipedia.org", "wiki", args.wiki, 8000)


if __name__ == "__main__":
    main()
