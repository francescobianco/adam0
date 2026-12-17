"""Compila il circuito portatile e le due interfacce nella cache locale del processo C."""
import argparse
import tempfile
from pathlib import Path

import numpy as np

from .donatore import ARCHIVIO
from .innesto import Innesto, MLP, proiezioni


def esporta(percorso, seme=0, casuale=False, adattivo=True):
    if percorso.resolve() == ARCHIVIO.resolve():
        raise ValueError("la cache non può sostituire i tensori del donatore")
    q = MLP.qwen()
    rng, interfacce, _ = np.random.SeedSequence(seme).spawn(3)
    if casuale:
        q = q.casuale(np.random.default_rng(rng))
    ramo = Innesto.prepara(q, proiezioni(np.random.default_rng(interfacce), q.d), adattivo)
    percorso.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=percorso.parent) as tmp:
        cache = Path(tmp) / "innesto.bin"
        with cache.open("wb") as f:
            f.write(b"ADAM0-I1")
            for a in (ramo.A.T, q.norm, q.gate, q.up, q.down, ramo.B.T):
                np.asarray(a, dtype="<f4", order="C").tofile(f)
        cache.replace(percorso)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--seme", type=int, default=0)
    ap.add_argument("--casuale", action="store_true")
    ap.add_argument("--fisso", action="store_true")
    ap.add_argument("--destinazione", type=Path)
    args = ap.parse_args()
    if not ARCHIVIO.exists():
        ap.error("prima estrai il circuito con make donatore")
    if args.destinazione is None:
        if args.casuale or args.fisso or args.seme:
            ap.error("specifica --destinazione per non sovrascrivere la cache del profilo standard")
        args.destinazione = ARCHIVIO.with_suffix(".bin")
    esporta(args.destinazione, args.seme, args.casuale, not args.fisso)
    print(f"cache per il processo C · {args.destinazione}")
