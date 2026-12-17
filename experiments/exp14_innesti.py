"""Esperimento 14 · Piccole reti innestate e macchie di confine. python3 -m experiments.exp14_innesti

Tre moduli specializzati (nucleo/moduli.py) si innestano in una copia del nucleo
congelato: un orologio a 1 Hz da DT, il massimo della CPU, un contatore di eventi
modulo 4 che legge F. Ciascuno legge pochi neuroni dell'ospite e scrive solo i propri.
Poi si macchiano solo le celle di una zona dell'innesto e si misura la coesione.

Zone (celle delle matrici W1 e W2):
- interno: da un neurone dell'innesto a un neurone dell'innesto;
- verso_innesto: da un neurone dell'ospite a uno dell'innesto;
- verso_ospite: da un neurone dell'innesto a uno dell'ospite;
- confine: verso_innesto e verso_ospite insieme.

Ogni configurazione fa girare il processo C invariato tre volte:
A0 copione A; A1 copione A con l'innesto che nasce in uno stato diverso;
B0 copione B, con le stesse scritture del mondo di A e parole diverse nel dialogo.

MISURE FISSATE PRIMA DELLA PRIMA ESECUZIONE
- ascolto: quota di (giro, neurone dell'innesto) che differiscono fra A0 e B0 (> 1e-6).
  Senza macchie è zero: l'innesto legge solo DT, CPU e F, uguali in A e B.
- influenza: quota di (giro, neurone del nucleo dell'ospite) che differiscono fra A0 e A1
  (> 1e-3). Senza macchie è zero: l'ospite non legge l'innesto.
- integrità: voce di A0 rispetto all'ospite pulito (rapporto di difflib).
- funzione: quota di giri di A0 in cui tutti i neuroni dell'innesto distano al massimo
  0,05 dalle regole in chiaro, simulate sugli stessi ingressi.
- coesione utile: ascolto > 0, influenza > 0, integrità ≥ 0,9 e funzione ≥ 0,9.
"""
import argparse
import csv
import re
import tempfile
from concurrent.futures import ProcessPoolExecutor
from difflib import SequenceMatcher
from itertools import product
from pathlib import Path

import numpy as np

from experiments.exp10_self import esegui, prepara
from experiments.exp13_macchie import COPIONE, GIRI, PESI
from nucleo import macchie as M
from nucleo import moduli as G

PAROLE_B = {"ciao": "mela", "Come stai?": "banana", "chi sei": "grazie", "grazie": "chi sei",
            "macchina": "ciao", "banana": "come stai", "zitto": "pera"}
COPIONE_B = [(t, PAROLE_B.get(m, m)) for t, m in COPIONE]
NASCITA_1 = {"GFASE": 0.5, "GMAX": 0.7, "GC0": 0.0, "GC2": 1.0}
ZONE = ("interno", "verso_innesto", "verso_ospite", "confine")
MAGNITUDINI = (0.01, 0.1, 0.3, 1.0, 3.0)
COPERTURE = (1e-3, 1e-2, 1e-1)
RAGGI = (0, 2)
_STATO = {}


def costruisci():
    return G.innesta(M.leggi(PESI), [f() for f in G.MODULI])


def zona_di(inn, nome_zona):
    """Maschera delle celle di una zona: f(matrice, righe, colonne) → bool."""
    s_g = np.zeros(inn.pesi.forme["W1"][1], dtype=bool)
    h_g = np.zeros(inn.pesi.forme["W1"][0], dtype=bool)
    for v in inn.indici_stato.values():
        s_g[v] = True
    for v in inn.indici_nascosti.values():
        h_g[v] = True

    def f(matrice, ii, jj):
        # W1: riga = nascosto (destinazione), colonna = stato (origine). W2 al contrario.
        dest, orig = (h_g[ii], s_g[jj]) if matrice == "W1" else (s_g[ii], h_g[jj])
        return {"interno": dest & orig, "verso_innesto": dest & ~orig,
                "verso_ospite": ~dest & orig, "confine": dest ^ orig}[nome_zona]
    return f


def celle_zona(inn, zona):
    out = []
    for m, nome in enumerate(M.MATRICI):
        R, C = inn.pesi.forme[nome]
        ii, jj = np.meshgrid(np.arange(R), np.arange(C), indexing="ij")
        ii, jj = ii.ravel(), jj.ravel()
        ok = zona(nome, ii, jj)
        out.append(np.stack([np.full(ok.sum(), m), ii[ok], jj[ok]], axis=1))
    return np.concatenate(out)


def genera_zona(inn, zona, cellule, copertura, raggio, magnitudo, seme):
    """Centri a caso fra le celle della zona finché la copertura della zona è raggiunta."""
    rng = np.random.default_rng([seme, 14])
    bersaglio = max(1, int(np.ceil(copertura * len(cellule))))
    toccate, centri = set(), []
    for q in rng.permutation(len(cellule)):
        c = cellule[q]
        mm = M.Macchie(c[None, :], raggio, magnitudo, seme)
        for nome, (_, ii, jj, _) in mm.celle(inn.pesi).items():
            ok = zona(nome, ii, jj)
            toccate |= {(nome, a, b) for a, b in zip(ii[ok].tolist(), jj[ok].tolist())}
        centri.append(c)
        if len(toccate) >= bersaglio:
            break
    return M.Macchie(np.array(centri), raggio, magnitudo, seme), len(toccate) / len(cellule)


def con_nascita(pesi, nomi_stato, valori):
    righe = list(pesi.sezioni["B2"])
    i = righe.index("NASCITA") + 1
    v = righe[i].split()
    for n, x in valori.items():
        v[nomi_stato.index(n)] = repr(float(x))
    righe[i] = " ".join(v)
    return M.Pesi(pesi.testa, pesi.forme, pesi.terne, {**pesi.sezioni, "B2": righe})


def nomi_stato(pesi):
    return [l.split()[1] for l in pesi.testa if re.fullmatch(r"\d+ \S+ (ingresso_continuo|"
            r"ingresso_a_richiesta|memoria_latente|memoria_visibile|uscita_continua)", l)]


def gira(pesi, copione, cartella, nome):
    percorso = Path(cartella) / f"{nome}.pesi"
    M.scrivi(pesi, percorso)
    with tempfile.TemporaryDirectory() as c:
        p = esegui(Path(c) / "s.stato", copione, GIRI, sincrono=False, pesi=percorso)
    voce = [re.sub(r"\d+", "#", v) for v in p.voce]
    return voce, p.nomi, p.tracce


def misura(inn, pesi, voce_pulita, cartella):
    nomi = nomi_stato(pesi)
    a0 = gira(pesi, COPIONE, cartella, "a0")
    a1 = gira(con_nascita(pesi, nomi, NASCITA_1), COPIONE, cartella, "a1")
    b0 = gira(pesi, COPIONE_B, cartella, "b0")
    traccia = a0[1]
    g = [n for m in inn.moduli for n in m.nomi]
    ig = [2 + traccia.index(n) for n in g]
    io = [2 + i for i, n in enumerate(traccia) if n not in g]
    TA0, TA1, TB0 = (x[2]["T"] for x in (a0, a1, b0))
    ascolto = float(np.mean(~np.isclose(TA0[:, ig], TB0[:, ig], atol=1e-6, rtol=0)))
    influenza = float(np.mean(~np.isclose(TA0[:, io], TA1[:, io], atol=1e-3, rtol=0)))
    integrita = SequenceMatcher(None, voce_pulita, a0[0], autojunk=False).ratio()
    S = a0[2]["S"]
    letti = [{k: row[2 + traccia.index(k)] for k in ("DT", "CPU", "F")} for row in S]
    rif = np.array([[r[n] for n in g] for r in G.simula(inn.moduli, letti)])
    funzione = float(np.mean(np.all(np.abs(TA0[:, ig] - rif) <= 0.05, axis=1)))
    return dict(ascolto=ascolto, influenza=influenza, integrita=integrita, funzione=funzione,
                voce_a1=SequenceMatcher(None, a0[0], a1[0], autojunk=False).ratio())


def _inizio():
    _STATO["inn"] = costruisci()
    _STATO["voce"] = [re.sub(r"\d+", "#", v) for v in esegui(
        Path(tempfile.mkdtemp()) / "s.stato", COPIONE, GIRI, sincrono=False, pesi=PESI).voce]
    _STATO["cartella"] = tempfile.mkdtemp()
    _STATO["zone"] = {z: zona_di(_STATO["inn"], z) for z in ZONE}
    _STATO["celle"] = {z: celle_zona(_STATO["inn"], _STATO["zone"][z]) for z in ZONE}


def _una(arg):
    zona, copertura, raggio, magnitudo, seme = arg
    inn, f = _STATO["inn"], _STATO["zone"][zona]
    mm, cop = genera_zona(inn, f, _STATO["celle"][zona], copertura, raggio, magnitudo, seme)
    pesi = mm.applica(inn.pesi, zona=f)
    r = misura(inn, pesi, _STATO["voce"], _STATO["cartella"])
    r["coesione_utile"] = int(r["ascolto"] > 0 and r["influenza"] > 0 and
                              r["integrita"] >= 0.9 and r["funzione"] >= 0.9)
    return dict(zona=zona, copertura=copertura, raggio=raggio, magnitudo=magnitudo, seme=seme,
                macchie=len(mm.centri), copertura_reale=cop, **r)


def stampa(righe):
    for zona in ZONE:
        print(f"\nZona «{zona}» · media su raggi e semi · righe: magnitudo, colonne: copertura")
        for chiave in ("ascolto", "influenza", "integrita", "funzione", "coesione_utile"):
            print(f"  {chiave:15}" + "".join(f"{c:>9.1%}" for c in COPERTURE))
            for m in MAGNITUDINI:
                v = [np.mean([r[chiave] for r in righe if r["zona"] == zona and r["magnitudo"] == m
                              and r["copertura"] == c]) for c in COPERTURE]
                print(f"  {m:>13g}  " + "".join(f"{x:9.1%}" for x in v))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--semi", type=int, default=3)
    ap.add_argument("--lavoratori", type=int, default=6)
    ap.add_argument("--csv", type=Path, default=Path("docs/risultati/exp14-innesti.csv"))
    args = ap.parse_args()
    prepara()
    _inizio()
    inn = _STATO["inn"]
    base = misura(inn, inn.pesi, _STATO["voce"], _STATO["cartella"])
    print("Innesto senza macchie:", {k: round(v, 4) for k, v in base.items()})
    assert base["ascolto"] == 0 and base["influenza"] == 0 and base["integrita"] == 1
    assert base["funzione"] == 1, "l'innesto non segue le sue regole"
    for zona in ZONE:
        print(f"  celle della zona {zona}: {len(_STATO['celle'][zona])}")
    prove = list(product(ZONE, COPERTURE, RAGGI, MAGNITUDINI, range(args.semi)))
    with ProcessPoolExecutor(args.lavoratori, initializer=_inizio) as pool:
        righe = list(pool.map(_una, prove, chunksize=4))
    stampa(righe)
    args.csv.parent.mkdir(parents=True, exist_ok=True)
    with args.csv.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(righe[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(righe)
    return righe


if __name__ == "__main__":
    main()
