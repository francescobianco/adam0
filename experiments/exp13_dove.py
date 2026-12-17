"""Esperimento 13, seconda fase · Dove agiscono le macchie. python3 -m experiments.exp13_dove

Ogni prova applica UNA macchia puntiforme (raggio 0, magnitudo 1) a una copia del modello
congelato e fa girare il processo C invariato sul copione della prima fase. Una cella di
W1 collega un neurone dello stato (origine) a un nascosto (destinazione, una regola).
Una cella di W2 collega un nascosto (origine) a un neurone dello stato (destinazione).

Due modi:
- esistenti: la cella è un peso già presente, scelto a caso;
- tutte: la cella è scelta a caso in tutta la rete, quasi sempre una connessione nuova.

Per ogni prova si registrano voce e stato come nella prima fase, e quali neuroni del
nucleo si sono scostati. Poi si raggruppano gli effetti per famiglia di neuroni.
"""
import argparse
import csv
import re
import tempfile
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from experiments.exp10_self import prepara
from experiments.exp13_macchie import PESI, confronta, esecuzione
from nucleo import macchie as M

MAGNITUDO = 1.0
_STATO = {}


def nomi(p):
    stato = [l.split()[1] for l in p.testa if re.fullmatch(r"\d+ \S+ \S+", l)
             and not l.split()[1] in ("relu", "step")][:p.forme["W1"][1]]
    nascosti = [l.split()[2] for l in p.testa if re.match(r"\d+ (relu|step) ", l)]
    return stato, nascosti


def famiglia(nome):
    """Il nome senza indici: cifre e suffissi di una lettera."""
    parti = [t for t in nome.split("_") if not t.isdigit() and len(t) > 1]
    return "_".join(parti) or nome


def _inizio():
    _STATO["p"] = M.leggi(PESI)
    _STATO["pulito"] = esecuzione(PESI)
    _STATO["cartella"] = tempfile.mkdtemp()


def _una(arg):
    k, m, i, j = arg
    p, pulito = _STATO["p"], _STATO["pulito"]
    mm = M.Macchie(np.array([[m, i, j]]), 0, MAGNITUDO, seme=k)
    percorso = Path(_STATO["cartella"]) / "macchiato.pesi"
    M.scrivi(mm.applica(p), percorso)
    voce0, T0 = pulito
    voce, T = esecuzione(percorso)
    v, s = confronta(pulito, (voce, T))
    diversi = (~np.isclose(T, T0, atol=1e-3, rtol=0)).any(axis=0) if T.shape == T0.shape else None
    righe = np.flatnonzero((~np.isclose(T, T0, atol=1e-3, rtol=0)).any(axis=1)) if diversi is not None else []
    return dict(k=k, matrice=M.MATRICI[m], riga=i, colonna=j, voce=v, stato=s,
                primo_giro=int(righe[0]) if len(righe) else -1,
                neuroni="" if diversi is None else " ".join(map(str, np.flatnonzero(diversi))))


def campione(p, n, modo, seme):
    rng = np.random.default_rng([seme, modo == "tutte"])
    aree = M.area(p, modo == "esistenti")
    quota = np.array([aree[x] for x in M.MATRICI], dtype=float)
    quota /= quota.sum()
    out = []
    for k in range(n):
        m = int(rng.choice(2, p=quota))
        nome = M.MATRICI[m]
        if modo == "esistenti":
            r, c, _ = p.terne[nome]
            q = int(rng.integers(len(r)))
            i, j = int(r[q]), int(c[q])
        else:
            i, j = (int(rng.integers(x)) for x in p.forme[nome])
        out.append((k, m, i, j))
    return out


def riassunto(righe, p, nomi_traccia):
    stato, nascosti = nomi(p)
    gruppi = defaultdict(list)
    for r in righe:
        if r["matrice"] == "W1":
            regola, neurone = nascosti[r["riga"]], stato[r["colonna"]]
        else:
            regola, neurone = nascosti[r["colonna"]], stato[r["riga"]]
        gruppi["regola", r["matrice"], famiglia(regola)].append(r)
        gruppi["neurone", r["matrice"], famiglia(neurone)].append(r)
    tabella = []
    for (tipo, mat, fam), rr in gruppi.items():
        cambia = [x["voce"] < 1 for x in rr]
        tabella.append(dict(tipo=tipo, matrice=mat, famiglia=fam, prove=len(rr),
                            voce_cambiata=float(np.mean(cambia)),
                            perdita_media=float(np.mean([1 - x["voce"] for x in rr])),
                            stato_cambiato=float(np.mean([x["stato"] > 0 for x in rr]))))
    tabella.sort(key=lambda t: (-t["voce_cambiata"] * t["prove"], t["famiglia"]))
    return tabella


def stampa(tabella, righe, nomi_traccia, minimo=15):
    n = len(righe)
    cambia = np.mean([r["voce"] < 1 for r in righe])
    stato = np.mean([r["stato"] > 0 for r in righe])
    print(f"  {n} macchie singole · voce cambiata {cambia:.1%} · stato cambiato {stato:.1%}")
    for tipo, titolo in (("regola", "regola (nascosto) toccata"), ("neurone", "neurone dello stato toccato")):
        print(f"  Per {titolo}, famiglie con almeno {minimo} prove, ordinate per effetti sulla voce:")
        print("    matrice  famiglia                  prove   voce cambiata   perdita media   stato cambiato")
        for t in [t for t in tabella if t["tipo"] == tipo and t["prove"] >= minimo][:12]:
            print(f"    {t['matrice']:7}  {t['famiglia']:24} {t['prove']:6d} {t['voce_cambiata']:14.1%} "
                  f"{t['perdita_media']:15.1%} {t['stato_cambiato']:15.1%}")
    conteggio = defaultdict(int)
    for r in righe:
        for q in r["neuroni"].split():
            conteggio[nomi_traccia[int(q)]] += 1
    toccati = sorted(conteggio.items(), key=lambda x: -x[1])[:10]
    print("  Neuroni del nucleo che si scostano più spesso:",
          ", ".join(f"{nome} {c / n:.1%}" for nome, c in toccati))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("-n", type=int, default=3000, help="macchie singole per modo")
    ap.add_argument("--lavoratori", type=int, default=6)
    ap.add_argument("--csv", type=Path, default=Path("docs/risultati"))
    args = ap.parse_args()
    prepara()
    p = M.leggi(PESI)
    with tempfile.TemporaryDirectory() as c:
        from experiments.exp10_self import esegui
        from experiments.exp13_macchie import COPIONE, GIRI
        nomi_traccia = esegui(Path(c) / "s.stato", COPIONE, GIRI, sincrono=False, pesi=PESI).nomi
    for modo in ("esistenti", "tutte"):
        with ProcessPoolExecutor(args.lavoratori, initializer=_inizio) as pool:
            righe = list(pool.map(_una, campione(p, args.n, modo, 0), chunksize=16))
        print(f"\nModo «{modo}»")
        tabella = riassunto(righe, p, nomi_traccia)
        stampa(tabella, righe, nomi_traccia)
        args.csv.mkdir(parents=True, exist_ok=True)
        for nome, dati in ((f"exp13-dove-{modo}.csv", righe), (f"exp13-dove-{modo}-famiglie.csv", tabella)):
            with (args.csv / nome).open("w", newline="") as f:
                w = csv.DictWriter(f, fieldnames=list(dati[0]), lineterminator="\n")
                w.writeheader()
                w.writerows(dati)


if __name__ == "__main__":
    main()
