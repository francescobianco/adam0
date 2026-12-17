"""Esperimento 12 · Un lettore innestato riconosce le parafrasi? python3 -m experiments.exp12_parafrasi

Quattro lettori sulle stesse 18 intenzioni (experiments/parafrasi.py):
1. nucleo: il processo C del profilo Io, con memoria vuota. Una frase è riconosciuta se
   ottiene la stessa risposta della forma canonica della sua intenzione.
2. trigrammi: conteggi di trigrammi di lettere e prototipi.
3. qwen: embedding e primi strati di Qwen2.5-0.5B, media sui token, prototipi.
4. casuale: la stessa architettura con pesi gaussiani dagli stessi momenti.

I prototipi sono medie dei vettori di calibrazione, dopo una standardizzazione per
dimensione stimata sulla calibrazione. Nessun gradiente. La profondità di Qwen si
sceglie con un leave-one-out sulla sola calibrazione, poi la prova la usa congelata.

CRITERIO FISSATO PRIMA DELLA PRIMA ESECUZIONE. Il lettore innestato è un successo se
sulla prova, alla profondità scelta, (a) riconosce almeno l'80% delle frasi e (b) supera
di almeno 10 punti sia il controllo casuale alla stessa profondità sia i trigrammi.
Altrimenti l'esito è negativo.
"""
import argparse
import re
import tempfile
import unicodedata
from collections import Counter
from pathlib import Path

import numpy as np

from experiments.exp10_self import esegui, prepara
from experiments.parafrasi import PARAFRASI, divisione

SOGLIA, VANTAGGIO = 0.80, 0.10


# ------------------------------------------------------------------ nucleo C
def risposta_nucleo(frase, giri=400):
    with tempfile.TemporaryDirectory() as c:
        p = esegui(Path(c) / "s.stato", [(1, frase)], giri)
    dopo = False
    for r in p.log:
        if "tu> " in r:
            dopo = True
        elif dopo and "adam0> " in r:
            # Il PID cambia a ogni processo: le cifre non distinguono le intenzioni.
            return re.sub(r"\d+", "#", r.split("adam0> ", 1)[1])
    return ""


def lettore_nucleo(cal, prova):
    canoniche = {k: risposta_nucleo(v[0]) for k, v in PARAFRASI.items()}
    doppie = {r for r, n in Counter(canoniche.values()).items() if n > 1}
    esiti = {}
    for nome, coppie in (("calibrazione", cal), ("prova", prova)):
        esiti[nome] = [(f, k, risposta_nucleo(f)) for f, k in coppie]
    return canoniche, doppie, esiti


# ------------------------------------------------------------------ prototipi
def standardizza(Xcal, *altri):
    mu, sd = Xcal.mean(0), Xcal.std(0) + 1e-6
    out = []
    for X in (Xcal, *altri):
        Z = (X - mu) / sd
        out.append(Z / (np.linalg.norm(Z, axis=1, keepdims=True) + 1e-12))
    return out


def prototipi(Z, y, classi):
    C = np.stack([Z[y == c].mean(0) for c in classi])
    return C / (np.linalg.norm(C, axis=1, keepdims=True) + 1e-12)


def classifica(Xcal, ycal, Xprova, classi):
    Zc, Zp = standardizza(Xcal, Xprova)
    return np.array(classi)[np.argmax(Zp @ prototipi(Zc, ycal, classi).T, axis=1)]


def lascia_uno_fuori(Xcal, ycal, classi):
    (Z,) = standardizza(Xcal)
    giuste = 0
    for i in range(len(Z)):
        resto = np.arange(len(Z)) != i
        C = prototipi(Z[resto], ycal[resto], classi)
        giuste += classi[int(np.argmax(C @ Z[i]))] == ycal[i]
    return giuste / len(Z)


def trigrammi(frasi, vocabolario=None):
    def pulisci(f):
        f = unicodedata.normalize("NFD", f.lower())
        f = "".join(c for c in f if c.isalnum() or c == " ")
        return f"  {' '.join(f.split())} "

    conteggi = [Counter(p[i:i + 3] for i in range(len(p) - 2)) for p in map(pulisci, frasi)]
    if vocabolario is None:
        vocabolario = sorted({g for c in conteggi for g in c})
    pos = {g: i for i, g in enumerate(vocabolario)}
    X = np.zeros((len(frasi), len(vocabolario)))
    for r, c in enumerate(conteggi):
        for g, n in c.items():
            if g in pos:
                X[r, pos[g]] = n
    return X, vocabolario


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--senza-nucleo", action="store_true", help="salta il processo C")
    args = ap.parse_args()
    from nucleo.lettore import Lettore

    cal, prova = divisione()
    classi = list(PARAFRASI)
    ycal = np.array([k for _, k in cal])
    yprova = np.array([k for _, k in prova])
    print(f"{len(classi)} intenzioni · {len(cal)} frasi di calibrazione · {len(prova)} di prova\n")

    risultati = {}
    if not args.senza_nucleo:
        prepara()
        canoniche, doppie, esiti = lettore_nucleo(cal, prova)
        for nome, righe in esiti.items():
            giuste = [r == canoniche[k] and r not in doppie for _, k, r in righe]
            risultati[f"nucleo · {nome}"] = np.mean(giuste)
        if doppie:
            print("Risposte canoniche condivise da più intenzioni:", doppie)
        print("Prova del nucleo, frasi non riconosciute:")
        for f, k, r in esiti["prova"]:
            if r != canoniche[k]:
                print(f"  [{k}] {f!r} → {r[:70]!r}")
        print()

    Xc, voc = trigrammi([f for f, _ in cal])
    Xp, _ = trigrammi([f for f, _ in prova], voc)
    tri = np.mean(classifica(Xc, ycal, Xp, classi) == yprova)
    risultati["trigrammi · prova"] = tri

    vettori = {}
    for nome, lettore in (("qwen", Lettore()), ("casuale", Lettore(casuale=0))):
        Vc = np.stack([lettore.vettori(f) for f, _ in cal])
        Vp = np.stack([lettore.vettori(f) for f, _ in prova])
        vettori[nome] = (Vc, Vp)

    print("Profondità · leave-one-out sulla calibrazione e accuratezza sulla prova")
    print("strati   qwen LOO  qwen prova   casuale LOO  casuale prova")
    loo, acc = {}, {}
    for z in range(vettori["qwen"][0].shape[1]):
        for nome, (Vc, Vp) in vettori.items():
            loo[nome, z] = lascia_uno_fuori(Vc[:, z], ycal, classi)
            acc[nome, z] = np.mean(classifica(Vc[:, z], ycal, Vp[:, z], classi) == yprova)
        print(f"{z:6d} {loo['qwen', z]:10.1%} {acc['qwen', z]:11.1%} "
              f"{loo['casuale', z]:13.1%} {acc['casuale', z]:14.1%}")
    scelta = max(range(vettori["qwen"][0].shape[1]), key=lambda z: (loo["qwen", z], -z))
    risultati[f"qwen · prova · {scelta} strati"] = acc["qwen", scelta]
    risultati[f"casuale · prova · {scelta} strati"] = acc["casuale", scelta]

    print("\nRiepilogo")
    for k, v in risultati.items():
        print(f"  {k:32} {v:6.1%}")
    q, c = acc["qwen", scelta], acc["casuale", scelta]
    esito = q >= SOGLIA and q - c >= VANTAGGIO and q - tri >= VANTAGGIO
    print(f"\nCriterio: ≥ {SOGLIA:.0%} e ≥ {VANTAGGIO*100:.0f} punti su casuale e trigrammi alla "
          f"profondità scelta ({scelta}) · {'SUCCESSO' if esito else 'ESITO NEGATIVO'}")
    Vc, Vp = vettori["qwen"]
    pred = classifica(Vc[:, scelta], ycal, Vp[:, scelta], classi)
    print("Errori del lettore innestato:")
    for (f, k), p in zip(prova, pred):
        if p != k:
            print(f"  [{k} → {p}] {f!r}")
    return risultati


if __name__ == "__main__":
    main()
