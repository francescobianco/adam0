"""Esperimento 13, terza fase · Che cosa cambiano le macchie. python3 -m experiments.exp13_cosa

Si riprendono le macchie puntiformi della seconda fase (exp13_dove) che hanno cambiato
la voce e si rieseguono conservando l'istante di ogni frase. Le frasi del modello pulito
e di quello macchiato si allineano con difflib e ogni differenza riceve una categoria:

- ritardo: stesso testo, istante diverso;
- lettere: testo simile (rapporto ≥ 0,6) ma non uguale, per esempio troncato;
- altra frase: una frase intera del repertorio del nucleo al posto di quella attesa;
- mancante: una frase attesa che non viene detta;
- in più: una frase detta in più;
- corrotta: un testo che non è nel repertorio e non somiglia a quello atteso.
"""
import argparse
import csv
import re
import tempfile
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from difflib import SequenceMatcher
from pathlib import Path

import numpy as np

from experiments.exp10_self import esegui, prepara
from experiments.exp13_dove import campione, famiglia, nomi
from experiments.exp13_macchie import COPIONE, GIRI, PESI
from nucleo import genera_pesi as g
from nucleo import macchie as M

CATEGORIE = ("ritardo", "lettere", "altra frase", "mancante", "in più", "corrotta")
REPERTORIO = {re.sub(r"\d+", "#", t).strip() for _, t in g.FRASI}
_STATO = {}


def frasi(pesi):
    with tempfile.TemporaryDirectory() as c:
        p = esegui(Path(c) / "s.stato", COPIONE, GIRI, sincrono=False, pesi=pesi)
    out = []
    for r in p.log:
        if "adam0> " in r:
            t = float(r[1:r.index("s]")])
            out.append((t, re.sub(r"\d+", "#", r.split("adam0> ", 1)[1]).strip()))
    return out


def nel_repertorio(testo):
    return testo in REPERTORIO or any(testo.startswith(f) for f in REPERTORIO if len(f) > 8)


def classifica(pulito, macchiato):
    a, b = [t for _, t in pulito], [t for _, t in macchiato]
    conta = Counter()
    for op, i1, i2, j1, j2 in SequenceMatcher(None, a, b, autojunk=False).get_opcodes():
        if op == "equal":
            conta["ritardo"] += sum(abs(pulito[i][0] - macchiato[j][0]) > 1e-9
                                    for i, j in zip(range(i1, i2), range(j1, j2)))
            continue
        coppie = list(zip(range(i1, i2), range(j1, j2))) if op == "replace" else []
        for i, j in coppie:
            if SequenceMatcher(None, a[i], b[j]).ratio() >= 0.6:
                conta["lettere"] += 1
            elif nel_repertorio(b[j]):
                conta["altra frase"] += 1
            else:
                conta["corrotta"] += 1
        conta["mancante"] += (i2 - i1) - len(coppie)
        for j in range(j1 + len(coppie), j2):
            conta["in più" if nel_repertorio(b[j]) else "corrotta"] += 1
    return conta


def _inizio():
    _STATO["p"] = M.leggi(PESI)
    _STATO["pulito"] = frasi(PESI)
    _STATO["cartella"] = tempfile.mkdtemp()


def _una(arg):
    k, m, i, j = arg
    percorso = Path(_STATO["cartella"]) / "macchiato.pesi"
    M.scrivi(M.Macchie(np.array([[m, i, j]]), 0, 1.0, seme=k).applica(_STATO["p"]), percorso)
    conta = classifica(_STATO["pulito"], frasi(percorso))
    return dict(k=k, matrice=M.MATRICI[m], riga=i, colonna=j, **{c: conta[c] for c in CATEGORIE})


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--risultati", type=Path, default=Path("docs/risultati"))
    ap.add_argument("--lavoratori", type=int, default=6)
    args = ap.parse_args()
    prepara()
    p = M.leggi(PESI)
    stato, nascosti = nomi(p)
    pulito = frasi(PESI)
    assert classifica(pulito, frasi(PESI)) == Counter(), "il modello pulito non è deterministico"
    for modo in ("esistenti", "tutte"):
        with (args.risultati / f"exp13-dove-{modo}.csv").open() as f:
            cambiate = {int(r["k"]) for r in csv.DictReader(f) if float(r["voce"]) < 1}
        prove = [x for x in campione(p, 3000, modo, 0) if x[0] in cambiate]
        with ProcessPoolExecutor(args.lavoratori, initializer=_inizio) as pool:
            righe = list(pool.map(_una, prove, chunksize=8))
        totale = Counter()
        per_famiglia = defaultdict(Counter)
        for r in righe:
            regola = nascosti[r["riga"]] if r["matrice"] == "W1" else nascosti[r["colonna"]]
            for c in CATEGORIE:
                totale[c] += r[c]
                per_famiglia[r["matrice"], famiglia(regola)][c] += r[c]
        n = sum(totale.values())
        print(f"\nModo «{modo}» · {len(righe)} macchie che cambiano la voce · {n} differenze "
              f"su {len(pulito)} frasi attese per prova")
        print("  " + " · ".join(f"{c} {totale[c] / n:.1%}" for c in CATEGORIE))
        print("  Per regola toccata (almeno 10 macchie):")
        conteggio = Counter((r["matrice"], famiglia(nascosti[r["riga"]] if r["matrice"] == "W1"
                                                    else nascosti[r["colonna"]])) for r in righe)
        for chiave, quante in conteggio.most_common():
            if quante < 10:
                break
            c = per_famiglia[chiave]
            s = sum(c.values())
            print(f"    {chiave[0]} {chiave[1]:16} {quante:4d} macchie · " +
                  " · ".join(f"{x} {c[x] / s:.0%}" for x in CATEGORIE if c[x]))
        with (args.risultati / f"exp13-cosa-{modo}.csv").open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(righe[0]), lineterminator="\n")
            w.writeheader()
            w.writerows(righe)


if __name__ == "__main__":
    main()
