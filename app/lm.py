"""İkinci görüş: Türkçe bir dil modeliyle sıfır-atış skor (eğitim gerektirmez).

Model metni okur ve her token için şunları hesaplar:
  nll  = -log p(gerçek token)          metnin model için ne kadar "şaşırtıcı" olduğu
  ent  = tahmin dağılımının entropisi   o noktada şaşırmanın ne kadar "normal" olduğu
  var  = log p'nin varyansı             (Fast-DetectGPT için)

Yöntemler (hepsinde DÜŞÜK skor = yapay zekâya benziyor):
  perplexity   token başına ortalama nll
  fastdetect   Fast-DetectGPT (Bao ve ark., 2024), analitik sürüm, işareti ters çevrilmiş

Model karşılaştırmasında (tools/compare_models.py) Türkçe metinlerde en iyi sonucu
ytu-ce-cosmos/Turkish-Gemma-9b-v0.1 + perplexity verdi (AUROC 0,87).
"""

from __future__ import annotations

import math
import threading
from dataclasses import asdict, dataclass
from typing import Callable

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

METHODS = {
    "perplexity": lambda s: s.nll / s.n,
    "fastdetect": lambda s: (s.nll - s.ent) / math.sqrt(max(s.var, 1e-9)),
}


@dataclass
class LMStats:
    nll: float = 0.0
    ent: float = 0.0
    var: float = 0.0
    n: int = 0

    def __iadd__(self, other: "LMStats") -> "LMStats":
        self.nll += other.nll
        self.ent += other.ent
        self.var += other.var
        self.n += other.n
        return self

    def score(self, method: str) -> float:
        return METHODS[method](self) if self.n else float("nan")

    def to_dict(self) -> dict:
        return asdict(self)


class LMScorer:
    CHUNK = 128  # olasılıklar kaç token'lık parçalar hâlinde hesaplansın (bellek için)

    def __init__(self, name: str, quant: str = "4bit", max_tokens: int = 512,
                 on_status: Callable[[str], None] | None = None):
        say = on_status or (lambda m: None)
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA bulunamadı; ikinci görüş modeli GPU gerektiriyor.")
        self.name, self.max_tokens = name, max_tokens
        self.device = "cuda"
        self._lock = threading.Lock()
        say(f"Tokenizer yükleniyor ({name})…")
        self.tokenizer = AutoTokenizer.from_pretrained(name)
        say(f"Model yükleniyor ({name}, {quant})…")
        kwargs: dict = {"dtype": torch.bfloat16}
        if quant == "4bit":
            kwargs["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.bfloat16
            )
            kwargs["device_map"] = "cuda"
            self.model = AutoModelForCausalLM.from_pretrained(name, **kwargs).eval()
        else:
            self.model = AutoModelForCausalLM.from_pretrained(name, **kwargs).to("cuda").eval()

    @torch.inference_mode()
    def stats(self, text: str) -> LMStats | None:
        # BOS eklenir (Gemma/Llama bunsuz anlamsız sonuç verir)
        ids = self.tokenizer(text, return_tensors="pt", truncation=True, max_length=self.max_tokens).input_ids
        if ids.shape[1] < 3:
            return None
        ids = ids.to(self.device)
        with self._lock:
            logits = self.model(ids).logits[0, :-1]
            targets = ids[0, 1:]
            acc = torch.zeros(3, dtype=torch.float64, device=self.device)
            for start in range(0, targets.numel(), self.CHUNK):
                sl = slice(start, start + self.CHUNK)
                logp = F.log_softmax(logits[sl].float(), dim=-1)
                p = logp.exp()
                mu = (p * logp).sum(-1)
                acc[0] -= logp.gather(-1, targets[sl].unsqueeze(-1)).sum()
                acc[1] -= mu.sum()
                acc[2] += ((p * logp.square()).sum(-1) - mu.square()).sum()
                del logp, p, mu
            del logits
            nll, ent, var = acc.tolist()
        return LMStats(nll, ent, var, int(targets.numel()))
