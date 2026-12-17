"""Piccole reti specializzate innestate in una copia del modello congelato.

Un modulo aggiunge neuroni in coda allo stato e ai nascosti. Legge neuroni dell'ospite
per nome e scrive solo i propri neuroni, quindi senza macchie l'ospite non cambia.
I nomi dei neuroni del modulo non hanno «_», così compaiono nella traccia del processo C.
Il processo C riceve solo il file dei pesi: non sa nulla dei moduli.

Ogni modulo ha anche le sue regole in chiaro (riferimento), che calcolano il passo
successivo dai valori letti, senza pesi.
"""
from dataclasses import dataclass

import numpy as np

from .macchie import Pesi


@dataclass(frozen=True)
class Modulo:
    nome: str
    stato: tuple       # (nome, nascita)
    nascosti: tuple    # (nome, tipo, bias, {neurone letto: peso})
    uscite: dict       # neurone del modulo → {nascosto: peso}
    riferimento: object  # funzione(valori letti: dict, stato del modulo: dict) → nuovo stato

    @property
    def nomi(self):
        return [n for n, _ in self.stato]

    @property
    def letti(self):
        return sorted({k for _, _, _, w in self.nascosti for k in w} - set(self.nomi))


def _gradino(x):
    return float(x > 0)


def orologio(f=1.0):
    """Fase a f Hz dal tempo trascorso DT, e un'onda quadra a metà giro."""
    def rif(v, s):
        x = s["GFASE"] + f * v["DT"]
        return {"GFASE": x - _gradino(x - 1), "GONDA": _gradino(x - .5) - _gradino(x - 1)}
    ingresso = {"GFASE": 1, "DT": f}
    return Modulo("orologio", (("GFASE", 0.0), ("GONDA", 0.0)), (
        ("innesto_fase_somma", "relu", 0.0, ingresso),
        ("innesto_fase_giro", "step", -1.0, ingresso),
        ("innesto_onda_meta", "step", -0.5, ingresso),
    ), {"GFASE": {"innesto_fase_somma": 1, "innesto_fase_giro": -1},
        "GONDA": {"innesto_onda_meta": 1, "innesto_fase_giro": -1}}, rif)


def massimo():
    """Il carico massimo della CPU visto finora: M' = M + relu(CPU − M)."""
    def rif(v, s):
        return {"GMAX": max(s["GMAX"], 0) + max(v["CPU"] - s["GMAX"], 0)}
    return Modulo("massimo", (("GMAX", 0.0),), (
        ("innesto_max_su", "relu", 0.0, {"CPU": 1, "GMAX": -1}),
        ("innesto_max_tieni", "relu", 0.0, {"GMAX": 1}),
    ), {"GMAX": {"innesto_max_su": 1, "innesto_max_tieni": 1}}, rif)


def contatore(k=4, guadagno=1.0):
    """Conta gli eventi modulo k in un registro a una sola cella accesa.

    Legge F, che vale 1 solo nel giro in cui arriva un evento (EVENTO ne conserva l'intensità).
    """
    nomi = [f"GC{i}" for i in range(k)]

    def rif(v, s):
        e = guadagno * v["F"]
        return {nomi[i]: _gradino(s[nomi[i]] - e - .5) + _gradino(s[nomi[i - 1]] + e - 1.5)
                for i in range(k)}
    nascosti = []
    uscite = {}
    for i, n in enumerate(nomi):
        nascosti.append((f"innesto_conta_resta_{i}", "step", -0.5, {n: 1, "F": -guadagno}))
        nascosti.append((f"innesto_conta_passa_{i}", "step", -1.5, {nomi[i - 1]: 1, "F": guadagno}))
        uscite[n] = {f"innesto_conta_resta_{i}": 1, f"innesto_conta_passa_{i}": 1}
    return Modulo("contatore", tuple((n, 1.0 if i == 0 else 0.0) for i, n in enumerate(nomi)),
                  tuple(nascosti), uscite, rif)


MODULI = (orologio, massimo, contatore)


def _vettore(righe, titolo):
    i = righe.index(titolo) + 1
    return i, np.array(righe[i].split(), dtype=float)


def _testo(v):
    return " ".join(repr(float(x)) if x != int(x) else str(int(x)) for x in v)


@dataclass(frozen=True)
class Innestata:
    pesi: Pesi
    moduli: tuple
    indici_stato: dict    # nome del modulo → indici dei suoi neuroni di stato
    indici_nascosti: dict  # nome del modulo → indici dei suoi nascosti


def innesta(p, moduli):
    """Una nuova copia dei pesi con i moduli in coda. L'originale non cambia."""
    testa = list(p.testa)
    i_stato = next(k for k, l in enumerate(testa) if l.startswith("STATO "))
    i_nasc = next(k for k, l in enumerate(testa) if l.startswith("NASCOSTI "))
    stato = testa[i_stato + 1:i_nasc - 1]
    nasc = testa[i_nasc + 2:]
    while nasc and not nasc[-1]:
        nasc.pop()
    nomi = [l.split()[1] for l in stato]
    nomi_nasc = [l.split()[2] for l in nasc]
    righe_b1, righe_b2 = list(p.sezioni["B1"]), list(p.sezioni["B2"])
    ib1, b1 = _vettore(righe_b1, "B1")
    ib2, b2 = _vettore(righe_b2, "B2")
    inas, nascita = _vettore(righe_b2, "NASCITA")
    terne = {k: [list(x) for x in v] for k, v in p.terne.items()}
    idx_s, idx_h = {}, {}
    for m in moduli:
        idx_s[m.nome] = list(range(len(nomi), len(nomi) + len(m.stato)))
        for n, v0 in m.stato:
            if n in nomi or "_" in n:
                raise ValueError(f"nome non valido o già presente: {n}")
            stato.append(f"{len(nomi)} {n} memoria_latente")
            nomi.append(n)
            b2 = np.append(b2, 0.0)
            nascita = np.append(nascita, v0)
        idx_h[m.nome] = list(range(len(nomi_nasc), len(nomi_nasc) + len(m.nascosti)))
        for n, tipo, bias, w in m.nascosti:
            j = len(nomi_nasc)
            nasc.append(f"{j} {tipo} {n} 0")
            nomi_nasc.append(n)
            b1 = np.append(b1, bias)
            for sorgente, peso in w.items():
                terne["W1"][0].append(j)
                terne["W1"][1].append(nomi.index(sorgente))
                terne["W1"][2].append(peso)
        for destinazione, w in m.uscite.items():
            for sorgente, peso in w.items():
                terne["W2"][0].append(nomi.index(destinazione))
                terne["W2"][1].append(nomi_nasc.index(sorgente))
                terne["W2"][2].append(peso)
    testa = (testa[:i_stato] + [f"STATO {len(nomi)}"] + stato + [""] +
             [f"NASCOSTI {len(nomi_nasc)}", testa[i_nasc + 1]] + nasc + [""])
    righe_b1[ib1] = _testo(b1)
    righe_b2[ib2] = _testo(b2)
    righe_b2[inas] = _testo(nascita)
    forme = {"W1": (len(nomi_nasc), len(nomi)), "W2": (len(nomi), len(nomi_nasc))}
    terne = {k: tuple(np.array(x, dtype=float if i == 2 else int) for i, x in enumerate(v))
             for k, v in terne.items()}
    return Innestata(Pesi(testa, forme, terne, {"B1": righe_b1, "B2": righe_b2}),
                     tuple(moduli), idx_s, idx_h)


def simula(moduli, letti, nascita=None):
    """Le regole in chiaro lungo una traccia: letti[t] = {neurone dell'ospite: valore}."""
    s = {n: v for m in moduli for n, v in m.stato}
    s.update(nascita or {})
    out = []
    for v in letti:
        nuovo = {}
        for m in moduli:
            nuovo.update(m.riferimento(v, {n: s[n] for n in m.nomi}))
        s = nuovo
        out.append(dict(s))
    return out
