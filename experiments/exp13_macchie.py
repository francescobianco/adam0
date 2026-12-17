"""Esperimento 13 · Macchie sul nucleo congelato. python3 -m experiments.exp13_macchie

Prima mappa: quali magnitudo, raggi e coperture cambiano il comportamento, e quanto.
Ogni prova macchia una copia di nucleo/pesi/adam0.pesi, la scrive in una cartella
temporanea e fa girare il processo C senza modifiche sullo stesso copione del modello
pulito. Il processo riceve solo un file di pesi.

Misure rispetto al modello pulito:
- voce: frazione delle frasi pronunciate che resta identica (allineamento di difflib);
- stato: frazione delle coppie (giro, neurone del nucleo) che si scostano più di 1e-3;
- rotto: il processo si ferma con un errore o non produce la traccia.
"""
import argparse
import csv
import re
import tempfile
from difflib import SequenceMatcher
from itertools import product
from pathlib import Path

import numpy as np

from experiments.exp10_self import NUCLEO, esegui, prepara
from nucleo import macchie as M

PESI = NUCLEO / "pesi" / "adam0.pesi"
GIRI = 900
COPIONE = [
    (20, "/evento 0.6"), (60, "ciao"), (100, "/evento 0.3"), (140, "Come stai?"),
    (220, "chi sei"), (300, "grazie"), (340, "/corpo 0.95 0.4"), (380, "macchina"),
    (460, "/senso 0.8"), (470, "/evento 0.9"), (520, "banana"), (600, "banana"),
    (680, "zitto"), (700, "ciao"), (800, "/corpo 0.2 0.5"), (840, "chi sei"),
]
MAGNITUDINI = (0.01, 0.1, 0.3, 1.0, 3.0, 10.0)
COPERTURE = (1e-4, 1e-3, 1e-2, 1e-1)
RAGGI = (0, 3, 10)


def esecuzione(pesi):
    with tempfile.TemporaryDirectory() as c:
        p = esegui(Path(c) / "s.stato", COPIONE, GIRI, sincrono=False, pesi=pesi)
    voce = [re.sub(r"\d+", "#", v) for v in p.voce]
    return voce, p.tracce["T"][:, 2:]


def confronta(pulito, macchiato):
    voce0, T0 = pulito
    voce, T = macchiato
    v = SequenceMatcher(None, voce0, voce, autojunk=False).ratio() if voce0 or voce else 1.0
    if T.shape != T0.shape:
        return v, 1.0
    diverso = ~np.isclose(T, T0, atol=1e-3, rtol=0) | ~np.isfinite(T)
    return v, float(diverso.mean())


def prova(p, pulito, copertura, raggio, magnitudo, seme, solo_esistenti, cartella):
    mm, cop = M.genera(p, copertura, raggio, magnitudo, seme, solo_esistenti)
    percorso = Path(cartella) / "macchiato.pesi"
    M.scrivi(mm.applica(p), percorso)
    try:
        voce, stato = confronta(pulito, esecuzione(percorso))
        rotto = 0
    except (RuntimeError, ValueError, IndexError, StopIteration):
        voce, stato, rotto = 0.0, 1.0, 1
    return dict(magnitudo=magnitudo, copertura=copertura, raggio=raggio, seme=seme,
                solo_esistenti=int(solo_esistenti), macchie=len(mm.centri),
                copertura_reale=cop, voce=voce, stato=stato, rotto=rotto)


def tabella(righe, raggio, chiave):
    print(f"  raggio {raggio} · {chiave} (media sui semi) · righe: magnitudo, colonne: copertura")
    print("        " + "".join(f"{c:>9.2%}" for c in COPERTURE))
    for m in MAGNITUDINI:
        celle = [np.mean([r[chiave] for r in righe if r["raggio"] == raggio and r["magnitudo"] == m
                          and r["copertura"] == c]) for c in COPERTURE]
        print(f"  {m:6g}" + "".join(f"{x:9.1%}" for x in celle))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--semi", type=int, default=3)
    ap.add_argument("--solo-esistenti", action="store_true", help="tocca solo i pesi già presenti")
    ap.add_argument("--csv", type=Path)
    args = ap.parse_args()
    prepara()
    p = M.leggi(PESI)
    pulito = esecuzione(PESI)
    ripetuto = esecuzione(PESI)
    assert confronta(pulito, ripetuto) == (1.0, 0.0), "il modello pulito non è deterministico"
    print(f"Modello pulito: {len(pulito[0])} frasi, traccia {pulito[1].shape[0]} giri × "
          f"{pulito[1].shape[1]} neuroni del nucleo. Ripetizione identica.")
    righe = []
    with tempfile.TemporaryDirectory() as cartella:
        for raggio, m, c, s in product(RAGGI, MAGNITUDINI, COPERTURE, range(args.semi)):
            righe.append(prova(p, pulito, c, raggio, m, s, args.solo_esistenti, cartella))
    modo = "solo pesi esistenti" if args.solo_esistenti else "tutte le celle"
    print(f"\n{len(righe)} prove · {modo} · scala: mediana dei |pesi| = "
          f"{p.scala('W1'):g} (W1), {p.scala('W2'):g} (W2)")
    for raggio in RAGGI:
        tabella(righe, raggio, "voce")
        tabella(righe, raggio, "stato")
    rotti = sum(r["rotto"] for r in righe)
    print(f"\nProcessi interrotti: {rotti}")
    if args.csv:
        args.csv.parent.mkdir(parents=True, exist_ok=True)
        with args.csv.open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(righe[0]))
            w.writeheader()
            w.writerows(righe)
    return righe


if __name__ == "__main__":
    main()
