import json
from dataclasses import asdict, dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CONFIG_PATH = ROOT / "config.json"


@dataclass
class Config:
    # İkinci görüş: sıfır-atış dil modeli (GPU). Boş bırakılırsa kapalıdır.
    lm_model: str = "ytu-ce-cosmos/Turkish-Gemma-9b-v0.1"
    lm_quant: str = "4bit"
    # Yöntem: perplexity | fastdetect (bkz. app/lm.py). DÜŞÜK skor = yapay zekâya benziyor.
    lm_method: str = "perplexity"
    lm_threshold_ai: float = 0.0     # kalibrasyonla ayarlanır
    lm_threshold_human: float = 0.0
    max_tokens: int = 512
    min_segment_words: int = 40
    max_segment_words: int = 160


def load_config() -> Config:
    if CONFIG_PATH.exists():
        data = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
        known = {k: v for k, v in data.items() if k in Config.__dataclass_fields__}
        return Config(**known)
    return Config()


def save_config(cfg: Config) -> None:
    CONFIG_PATH.write_text(json.dumps(asdict(cfg), indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
