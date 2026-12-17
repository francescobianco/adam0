"""Controllo opzionale indipendente con safetensors, torch e Transformers."""
import numpy as np
import torch
import transformers
from safetensors.torch import load_file
from transformers.models.qwen2.modeling_qwen2 import Qwen2Config, Qwen2MLP, Qwen2RMSNorm

from nucleo import donatore
from nucleo.innesto import MLP


@torch.no_grad()
def verifica():
    torch.set_num_threads(1)
    w = load_file(str(donatore.ARCHIVIO))
    config = Qwen2Config(hidden_size=896, intermediate_size=4864, hidden_act="silu", rms_norm_eps=1e-6)
    norm = Qwen2RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
    mlp = Qwen2MLP(config)
    prefisso = donatore.PREFISSO
    norm.load_state_dict({"weight": w[prefisso + "post_attention_layernorm.weight"]})
    mlp.load_state_dict({k: w[prefisso + "mlp." + k] for k in mlp.state_dict()})
    circuito = MLP.qwen()
    rng = np.random.default_rng(42)
    print(f"Transformers {transformers.__version__} · torch {torch.__version__} · CPU FP32")
    for scala in (0, 1e-5, 1e-3, 0.1, 1, 10):
        x = rng.standard_normal((16, circuito.d), dtype=np.float32) * scala
        atteso = mlp(norm(torch.from_numpy(x))).numpy()
        misurato = circuito(x)
        errore = np.max(np.abs(misurato - atteso))
        print(f"  scala {scala:7g} · max |Δ| {errore:.3g}")
        np.testing.assert_allclose(misurato, atteso, atol=1e-5, rtol=1e-5)
        np.testing.assert_allclose(circuito(x[0]), atteso[0], atol=1e-5, rtol=1e-5)


if __name__ == "__main__":
    verifica()
