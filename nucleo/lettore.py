"""Esperimento 12. Embedding e primi strati di Qwen2.5-0.5B come organo di lettura.

Si scaricano dalla stessa revisione fissata dell'esperimento 09:
- tokenizer.json (BPE a byte, reimplementato qui senza librerie esterne);
- le sole righe della matrice degli embedding che servono alle frasi date;
- gli strati 0 … STRATI-1, attenzione compresa.

Nessun gradiente. Il modulo calcola gli stati nascosti, la scelta dei prototipi
è nell'esperimento.
"""
import argparse
import hashlib
import json
import re
import tempfile
import unicodedata
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from pathlib import Path
from urllib.request import Request, urlopen

import numpy as np

from . import donatore as d

STRATI = 4
CARTELLA = Path(__file__).parent / "innesti" / "lettore"
D, TESTE, TESTE_KV, DIM_TESTA, TETA, EPS = 896, 14, 2, 64, 1e6, 1e-6
NOMI_STRATO = ("input_layernorm.weight", "self_attn.q_proj.weight", "self_attn.q_proj.bias",
               "self_attn.k_proj.weight", "self_attn.k_proj.bias", "self_attn.v_proj.weight",
               "self_attn.v_proj.bias", "self_attn.o_proj.weight",
               "post_attention_layernorm.weight", "mlp.gate_proj.weight", "mlp.up_proj.weight",
               "mlp.down_proj.weight")
# Fissati alla prima estrazione: l'intestazione con gli offset è già fissata in donatore.
SHA_TOKENIZER = "c0382117ea329cdf097041132f6d735924b697924d6f6fc3945713e96ce87539"
SHA_STRATI = {
    0: "33cacbcd2fa22913e9416ad312e759564ffd7bd7696d8050998cee88f0e0d85f",
    1: "8e566ccf2b805205d37461308278b7012aa5597c853db8d3447c23ba4bee273f",
    2: "18849d85d563e2dc029b4f414742e7e8e6b532b0e8a6678c6763f84fbc5507ee",
    3: "b945c913205b86a9d3b485d2b33fccddaad1afc9e4204d867f972b0abcb68f88",
}


def _scarica(nome, inizio=None, n=None):
    richiesta = {"Range": f"bytes={inizio}-{inizio+n-1}"} if n else {}
    with urlopen(Request(f"{d.URL}/{nome}", headers=richiesta), timeout=300) as r:
        dati = r.read()
    if n is not None and len(dati) != n:
        raise ValueError(f"{nome}: ricevuti {len(dati)} byte invece di {n}")
    return dati


def _sha(dati):
    return hashlib.sha256(dati).hexdigest()


def _indice():
    h = d.leggi("model.safetensors", None, 0, d.N_HEADER)
    d.verifica(h, d.SHA_HEADER)
    return json.loads(h[8:])


def estrai(frasi, cartella=CARTELLA, strati=STRATI):
    """Scarica e verifica. Le righe degli embedding sono solo quelle delle frasi."""
    cartella.mkdir(parents=True, exist_ok=True)
    tok_bytes = _scarica("tokenizer.json")
    if SHA_TOKENIZER and _sha(tok_bytes) != SHA_TOKENIZER:
        raise ValueError("tokenizer.json inatteso")
    (cartella / "tokenizer.json").write_bytes(tok_bytes)
    _tokenizer.cache_clear()
    idx = _indice()
    base = d.N_HEADER
    hash_strati = {}
    tensori = {}
    for l in range(strati):
        chiavi = [f"model.layers.{l}.{n}" for n in NOMI_STRATO]
        inizio = min(idx[k]["data_offsets"][0] for k in chiavi)
        fine = max(idx[k]["data_offsets"][1] for k in chiavi)
        if sum(idx[k]["data_offsets"][1] - idx[k]["data_offsets"][0] for k in chiavi) != fine - inizio:
            raise ValueError(f"lo strato {l} non è contiguo")
        blocco = _scarica("model.safetensors", base + inizio, fine - inizio)
        hash_strati[l] = _sha(blocco)
        if SHA_STRATI.get(l, hash_strati[l]) != hash_strati[l]:
            raise ValueError(f"SHA-256 inatteso per lo strato {l}")
        for k in chiavi:
            a, b = idx[k]["data_offsets"]
            tensori[k] = np.frombuffer(blocco, "<u2", (b - a) // 2, a - inizio).reshape(idx[k]["shape"])
    ids = sorted({t for f in frasi for t in codifica(f, cartella)})
    a0 = idx["model.embed_tokens.weight"]["data_offsets"][0]
    riga = 2 * D

    def una(t):
        return np.frombuffer(_scarica("model.safetensors", base + a0 + t * riga, riga), "<u2")

    with ThreadPoolExecutor(8) as pool:
        righe = np.stack(list(pool.map(una, ids)))
    meta = {"model": d.MODELLO, "revision": d.REVISIONE, "license": "Apache-2.0",
            "layers": strati, "sha256_tokenizer": _sha(tok_bytes),
            "sha256_layers": hash_strati, "sha256_embedding_rows": _sha(righe.tobytes()),
            "tokens": len(ids)}
    with tempfile.NamedTemporaryFile(dir=cartella, suffix=".npz", delete=False) as f:
        np.savez(f, ids=np.array(ids), embedding=righe, **{k: v for k, v in tensori.items()})
    Path(f.name).replace(cartella / "pesi.npz")
    (cartella / "provenienza.json").write_text(json.dumps(meta, indent=1))
    _pesi.cache_clear()
    return meta


# ------------------------------------------------------------------ tokenizer
# Il pretokenizzatore di Qwen2 usa \p{L} e \p{N}. In Python: lettere = [^\W\d_], cifre = \d.
_PRE = re.compile(r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|(?:(?![\r\n])[\W_])?[^\W\d_]+|\d"
                  r"| ?(?:(?!\s)[\W_])+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+")


def _byte_unicode():
    b = list(range(33, 127)) + list(range(161, 173)) + list(range(174, 256))
    c = b[:]
    n = 0
    for x in range(256):
        if x not in b:
            b.append(x)
            c.append(256 + n)
            n += 1
    return dict(zip(b, map(chr, c)))


@lru_cache(maxsize=2)
def _tokenizer(cartella=CARTELLA):
    t = json.loads((Path(cartella) / "tokenizer.json").read_text())
    m = t["model"]
    if m["type"] != "BPE" or t["normalizer"]["type"] != "NFC":
        raise ValueError("tokenizer inatteso")
    fusioni = [tuple(x.split(" ")) if isinstance(x, str) else tuple(x) for x in m["merges"]]
    return m["vocab"], {p: i for i, p in enumerate(fusioni)}, _byte_unicode()


def _bpe(parola, ranghi):
    pezzi = list(parola)
    while len(pezzi) > 1:
        coppie = [(ranghi.get((a, b), 1 << 30), i) for i, (a, b) in enumerate(zip(pezzi, pezzi[1:]))]
        r, i = min(coppie)
        if r == 1 << 30:
            break
        pezzi[i:i + 2] = [pezzi[i] + pezzi[i + 1]]
    return pezzi


def codifica(testo, cartella=CARTELLA):
    vocab, ranghi, mappa = _tokenizer(cartella)
    ids = []
    for p in _PRE.findall(unicodedata.normalize("NFC", testo)):
        for pezzo in _bpe("".join(mappa[b] for b in p.encode()), ranghi):
            ids.append(vocab[pezzo])
    return ids


def decodifica(ids, cartella=CARTELLA):
    vocab, _, mappa = _tokenizer(cartella)
    inverso = {v: k for k, v in vocab.items()}
    byte = {c: b for b, c in mappa.items()}
    return bytes(byte[c] for i in ids for c in inverso[i]).decode()


# ------------------------------------------------------------------ modello
def _bf16(x):
    x = np.asarray(x, dtype=np.uint32) << 16
    return x.view(np.float32)


@lru_cache(maxsize=1)
def _pesi(cartella=CARTELLA):
    z = np.load(Path(cartella) / "pesi.npz")
    return {k: _bf16(z[k]) if k != "ids" else z[k] for k in z.files}


class Lettore:
    """Embedding e strati di Qwen2 in FP32. casuale: stessi momenti, valori gaussiani."""

    def __init__(self, cartella=CARTELLA, casuale=None):
        p = dict(_pesi(cartella))
        self.riga = {int(t): i for i, t in enumerate(p.pop("ids"))}
        if casuale is not None:
            rng = np.random.default_rng(casuale)
            p = {k: (rng.standard_normal(v.shape, dtype=np.float32) * v.std() + v.mean()
                     ).astype(np.float32) for k, v in p.items()}
        self.E = p.pop("embedding")
        self.strati = sorted({int(k.split(".")[2]) for k in p})
        self.p = p
        self.cartella = cartella

    def _w(self, l, nome):
        return self.p[f"model.layers.{l}.{nome}"]

    @staticmethod
    def _rms(x, w):
        return x / np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + EPS) * w

    @staticmethod
    def _rope(x):
        T = x.shape[0]
        inv = TETA ** (-np.arange(0, DIM_TESTA, 2, dtype=np.float64) / DIM_TESTA)
        ang = np.outer(np.arange(T), inv)
        cos = np.concatenate([np.cos(ang)] * 2, -1)[:, None, :].astype(np.float32)
        sin = np.concatenate([np.sin(ang)] * 2, -1)[:, None, :].astype(np.float32)
        meta = DIM_TESTA // 2
        ruotato = np.concatenate([-x[..., meta:], x[..., :meta]], -1)
        return x * cos + ruotato * sin

    def stati(self, ids):
        """Gli stati nascosti dopo 0, 1, …, len(strati) strati: (profondità, token, D)."""
        h = self.E[[self.riga[t] for t in ids]].astype(np.float32)
        T = len(ids)
        uscite = [h.copy()]
        maschera = np.triu(np.full((T, T), -np.inf, dtype=np.float32), 1)
        for l in self.strati:
            x = self._rms(h, self._w(l, "input_layernorm.weight"))
            q = (x @ self._w(l, "self_attn.q_proj.weight").T + self._w(l, "self_attn.q_proj.bias"))
            k = (x @ self._w(l, "self_attn.k_proj.weight").T + self._w(l, "self_attn.k_proj.bias"))
            v = (x @ self._w(l, "self_attn.v_proj.weight").T + self._w(l, "self_attn.v_proj.bias"))
            q = self._rope(q.reshape(T, TESTE, DIM_TESTA))
            k = self._rope(k.reshape(T, TESTE_KV, DIM_TESTA))
            v = v.reshape(T, TESTE_KV, DIM_TESTA)
            gruppo = TESTE // TESTE_KV
            k, v = np.repeat(k, gruppo, axis=1), np.repeat(v, gruppo, axis=1)
            s = np.einsum("thd,shd->hts", q, k) / np.sqrt(DIM_TESTA) + maschera
            s = np.exp(s - s.max(-1, keepdims=True))
            s /= s.sum(-1, keepdims=True)
            a = np.einsum("hts,shd->thd", s, v).reshape(T, D)
            h = h + a @ self._w(l, "self_attn.o_proj.weight").T
            x = self._rms(h, self._w(l, "post_attention_layernorm.weight"))
            g = x @ self._w(l, "mlp.gate_proj.weight").T
            u = x @ self._w(l, "mlp.up_proj.weight").T
            h = h + (g / (1 + np.exp(-g)) * u) @ self._w(l, "mlp.down_proj.weight").T
            uscite.append(h.copy())
        return np.stack(uscite)

    def vettori(self, frase, prefisso="Domanda:"):
        """Media sui token della frase. Il prefisso assorbe l'attenzione del primo token."""
        p = codifica(prefisso, self.cartella)
        f = codifica(" " + frase.strip(), self.cartella)
        return self.stati(p + f)[:, len(p):].mean(axis=1)


if __name__ == "__main__":
    from experiments.parafrasi import PARAFRASI

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--strati", type=int, default=STRATI)
    args = ap.parse_args()
    frasi = [f for v in PARAFRASI.values() for f in v] + ["Domanda:"]
    meta = estrai([" " + f for f in frasi] + ["Domanda:"], strati=args.strati)
    print(json.dumps(meta, indent=1))
