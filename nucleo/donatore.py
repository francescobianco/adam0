"""Estrae un solo blocco di Qwen2.5 in safetensors, senza caricare codice del donatore.

Il profilo è fissato a una revisione. Anche la strada locale controlla gli hash prima
di interpretare i dati. Il resto del checkpoint e il tokenizer non sono necessari.
"""
import argparse
import hashlib
import json
import tempfile
from pathlib import Path
from urllib.request import Request, urlopen

import numpy as np


MODELLO = "Qwen/Qwen2.5-0.5B"
REVISIONE = "060db6499f32faf8b98477b0a26969ef7d8b9987"
URL = f"https://huggingface.co/{MODELLO}/resolve/{REVISIONE}"
BLOCCO = 12
PREFISSO = f"model.layers.{BLOCCO}."
NOMI = ("mlp.down_proj.weight", "mlp.gate_proj.weight", "mlp.up_proj.weight",
        "post_attention_layernorm.weight")
ARCHIVIO = Path(__file__).parent / "innesti" / "qwen2.5-0.5b-12.safetensors"
SHA_CONFIG = "479dcf0c5286339e41ad3992cd08ae88a467c4187587936248e2b7c96283484b"
SHA_HEADER = "a1ad4b586dee7de313404262f716dee70a0a3c75cdcef6bd7860fd955b117e14"
SHA_DATI = "cb4d590865b0af95e35aaff69f13e8a8814fbe75bb7c17c13e1e7605f1172cef"
N_HEADER = 32288
N_DATI = 26150656
PROVENIENZA = {
    "format": "pt", "adam0": "rmsnorm-swiglu-v1", "model": MODELLO, "revision": REVISIONE,
    "license": "Apache-2.0", "layer": str(BLOCCO), "source": URL + "/model.safetensors",
    "norm": "post_attention_layernorm", "eps": "1e-06", "activation": "silu",
    "residual": "excluded", "sha256_config": SHA_CONFIG, "sha256_header": SHA_HEADER,
    "sha256_payload": SHA_DATI,
}


def verifica(dati, sha):
    if hashlib.sha256(dati).hexdigest() != sha:
        raise ValueError(f"SHA-256 inatteso, atteso {sha}")


def leggi(nome, cartella, inizio=0, n=None):
    if cartella is not None:
        with (cartella / nome).open("rb") as f:
            f.seek(inizio)
            return f.read(n if n is not None else 4096)
    richiesti = {"Range": f"bytes={inizio}-{inizio+n-1}"} if n else {}
    with urlopen(Request(f"{URL}/{nome}", headers=richiesti), timeout=90) as r:
        if n and (r.status != 206 or not r.headers.get("Content-Range", "").startswith(
                f"bytes {inizio}-{inizio+n-1}/")):
            raise ValueError("il server non supporta l'intervallo richiesto")
        return r.read(n + 1 if n else 4096)


def intestazione():
    d, m = 896, 4864
    indice = {"__metadata__": PROVENIENZA}
    pos = 0
    for nome, forma in zip(NOMI, ([d, m], [m, d], [m, d], [d])):
        fine = pos + 2 * int(np.prod(forma))
        indice[PREFISSO + nome] = {"dtype": "BF16", "shape": forma, "data_offsets": [pos, fine]}
        pos = fine
    return indice


def estrai(destinazione=ARCHIVIO, cartella=None):
    config = leggi("config.json", cartella)
    verifica(config, SHA_CONFIG)
    c = json.loads(config)
    if (c["model_type"], c["hidden_act"], c["rms_norm_eps"], c["hidden_size"],
            c["intermediate_size"]) != ("qwen2", "silu", 1e-6, 896, 4864):
        raise ValueError("profilo Qwen incompatibile")
    header = leggi("model.safetensors", cartella, 0, N_HEADER)
    verifica(header, SHA_HEADER)
    origine = json.loads(header[8:])
    indice = intestazione()
    primo = origine[PREFISSO + NOMI[0]]["data_offsets"][0]
    for nome in NOMI:
        chiave = PREFISSO + nome
        campi = indice[chiave]
        if origine[chiave] != {**campi, "data_offsets": [primo + x for x in campi["data_offsets"]]}:
            raise ValueError(f"tensore incompatibile {chiave}")
    dati = leggi("model.safetensors", cartella, N_HEADER + primo, N_DATI)
    verifica(dati, SHA_DATI)
    h = json.dumps(indice, separators=(",", ":")).encode()
    h += b" " * (-len(h) % 8)
    destinazione.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=destinazione.parent) as tmp:
        blocco = Path(tmp) / "blocco.safetensors"
        with blocco.open("wb") as f:
            f.write(len(h).to_bytes(8, "little"))
            f.write(h)
            f.write(dati)
        blocco.replace(destinazione)


def tensori(percorso=ARCHIVIO):
    """Legge solo il profilo verificato. L'estensione BF16 → FP32 è esatta."""
    with percorso.open("rb") as f:
        n = int.from_bytes(f.read(8), "little")
        if not 0 < n <= 65536 or json.loads(f.read(n)) != intestazione():
            raise ValueError("intestazione o provenienza del circuito incompatibile")
        dati = f.read(N_DATI + 1)
    verifica(dati, SHA_DATI)
    indice = intestazione()
    for nome in NOMI:
        entry = indice[PREFISSO + nome]
        a, b = entry["data_offsets"]
        parole = np.frombuffer(dati, "<u2", (b - a) // 2, a).astype(np.uint32)
        parole <<= 16
        yield parole.view(np.float32).reshape(entry["shape"])


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--da", type=Path, help="directory locale del checkpoint originale")
    ap.add_argument("--destinazione", type=Path, default=ARCHIVIO)
    args = ap.parse_args()
    try:
        estrai(args.destinazione, args.da)
    except (OSError, ValueError) as e:
        ap.error(str(e))
    print(f"{MODELLO} · strato {BLOCCO} · {args.destinazione} · {N_DATI} byte BF16 · {SHA_DATI}")
