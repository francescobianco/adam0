"""Gli stessi pesi sparsi del processo C, eseguiti come due strati sincroni.

H → S trasporta le tre coordinate dell'organo sperimentale, S → H calcola il nuovo
valore. Il profilo di dialogo le contiene già. All'ospite di base si aggiungono in coda.
"""
from dataclasses import dataclass
from functools import lru_cache

import numpy as np
from scipy.sparse import csr_matrix

from . import genera_pesi
from .anello import Anello
from .innesto import percezione


def _matrice(pesi, bias, n):
    # Prima il bias, poi le colonne in ordine, come nel passo sparso in adam0.c.
    righe, colonne, valori = [], [], []
    for (i, j), v in pesi.items():
        righe.append(i)
        colonne.append(j + 1)
        valori.append(v)
    for i in np.flatnonzero(bias):
        righe.append(i)
        colonne.append(0)
        valori.append(bias[i])
    return csr_matrix((valori, (righe, colonne)), shape=(len(bias), n + 1), dtype=float)


@dataclass(frozen=True)
class Pesi:
    nomi: dict
    W1: csr_matrix
    W2: csr_matrix
    soglia: np.ndarray
    nascita: np.ndarray
    z: slice
    registro: slice

    @classmethod
    def da_generatore(cls, nomi, rete):
        unita, w1, b1, w2, b2, nascita = rete
        soglia = np.array([u[0] == "step" for u in unita])
        if "MCPU" in nomi:
            i = nomi["MCPU"]
            j = next(k for k, u in enumerate(unita) if u[1] == "registro_MCPU")
        else:
            i, j = len(b2), len(b1)
            b1, b2 = np.pad(b1, (0, 3)), np.pad(b2, (0, 3))
            soglia, nascita = np.pad(soglia, (0, 3)), np.pad(nascita, (0, 3))
            w2 = {**w2, **{(i+k, j+k): 1 for k in range(3)}}
            nomi = dict(nomi, MCPU=i, MRAM=i+1, MACCORDO=i+2)
        return cls(nomi, _matrice(w1, b1, len(b2)), _matrice(w2, b2, len(b1)), soglia, nascita,
                   slice(i, i+3), slice(j, j+3))


@lru_cache(maxsize=1)
def originali():
    return Pesi.da_generatore(genera_pesi.IDX, genera_pesi.costruisci())


@lru_cache(maxsize=1)
def dialogo():
    from .genera_io import Io
    profilo = Io()
    nomi = {nome: i for i, (nome, _) in enumerate(genera_pesi.stato(profilo))}
    return Pesi.da_generatore(nomi, genera_pesi.costruisci(profilo))


def _applica(W, x):
    a = np.empty((*x.shape[:-1], W.shape[1]), dtype=x.dtype)
    a[..., 0] = 1
    a[..., 1:] = x
    return (W @ a.T).T


class Nascosti:
    def __init__(self, pesi, innesto):
        self.pesi = pesi
        self.innesto = innesto
        self.ingressi = len(pesi.nascita)
        self.uscite = len(pesi.soglia)

    def calcola(self, s, h):
        p = self.pesi
        np.maximum(_applica(p.W1, s), 0, out=h)
        h[..., p.soglia] = h[..., p.soglia] > 0
        i = p.nomi
        evento = s[..., i["F"]]
        if "CAMPIONE" in i:
            evento = np.maximum(evento, s[..., i["CAMPIONE"]])
        h[..., p.registro] = percezione(s[..., i["CPU"]], s[..., i["RAM"]], evento,
                                       s[..., p.z], self.innesto)


class Taglio:
    def __init__(self, pesi):
        self.pesi = pesi
        self.ingressi = len(pesi.soglia)
        self.uscite = len(pesi.nascita)

    def calcola(self, h, s):
        s[:] = _applica(self.pesi.W2, h)


def crea(innesto=None, *, pesi=None, batch=None, stato=None):
    p = pesi or originali()
    nascosti = Nascosti(p, None)
    if stato is None:
        s = p.nascita.copy()
        s[p.nomi["CPU"]] = s[p.nomi["RAM"]] = 0.5
        h = np.empty(nascosti.uscite)
        nascosti.calcola(s, h)  # la nascita della seconda traiettoria è comune a tutti
        stato = (s, h)
        if batch is not None:
            stato = tuple(np.tile(v, (batch, 1)) for v in stato)
    nascosti.innesto = innesto
    return Anello([Taglio(p), nascosti], stato)
