"""Un solo clock per tutti gli strati. L'indice di uno strato è quello della sua uscita.

Lo stato è una tupla di vettori (o matrici con un esperimento indipendente per riga).
Un impulso (strato, neurone) sovrascrive una coordinata PRIMA della fotografia del tick.
La lettura pubblica restituisce copie, valide anche dopo il riuso dei due buffer.
"""
from concurrent.futures import wait
from dataclasses import dataclass
from typing import Protocol

import numpy as np


class Strato(Protocol):
    ingressi: int
    uscite: int

    def calcola(self, x, destinazione):
        """Legge solo x e scrive tutte le uscite. Nessuno stato privato tra tick."""


@dataclass(frozen=True)
class Denso:
    W: np.ndarray
    b: np.ndarray
    attivazione: object = np.tanh
    # Scostamenti rispetto alla destinazione. L'arco da -1 è sempre presente.
    aggiuntivi: tuple = ()

    def __post_init__(self):
        if self.W.ndim != 2 or self.b.shape != (self.W.shape[0],):
            raise ValueError("dimensioni incompatibili di matrice e bias")

    @property
    def ingressi(self):
        return self.W.shape[1]

    @property
    def uscite(self):
        return self.W.shape[0]

    def calcola(self, x, destinazione):
        np.matmul(x, self.W.T, out=destinazione)
        destinazione += self.b
        if self.attivazione is not None:
            self.attivazione(destinazione, out=destinazione)


class Anello:
    def __init__(self, strati, stato=None, *, dtype=np.float64):
        self.strati = tuple(strati)
        self.ordine = tuple(range(len(self.strati)))
        if not self.strati or np.dtype(dtype).kind != "f":
            raise ValueError("servono almeno uno strato e attivazioni in virgola mobile")
        self.fonti = []
        for i, s in enumerate(self.strati):
            indici = (-1, *getattr(s, "aggiuntivi", ()))
            fonti = tuple((i + k) % len(self.strati) for k in indici)
            if len(set(fonti)) != len(fonti):
                raise ValueError(f"arco duplicato verso lo strato {i}")
            self.fonti.append(fonti)
            if s.uscite < 1 or s.ingressi != sum(self.strati[j].uscite for j in fonti):
                raise ValueError(f"dimensioni incompatibili all'ingresso dello strato {i}")
        if stato is None:
            stato = [np.zeros(s.uscite) for s in self.strati]
        self._ora = tuple(np.array(x, dtype=dtype, copy=True, order="C") for x in stato)
        if len(self._ora) != len(self.strati) or self._ora[0].ndim not in (1, 2):
            raise ValueError("serve un vettore o una matrice per ogni strato")
        prefisso = self._ora[0].shape[:-1]
        for s, x in zip(self.strati, self._ora):
            if x.shape != (*prefisso, s.uscite) or not np.isfinite(x).all():
                raise ValueError("stato iniziale incompatibile")
        self._dopo = tuple(np.empty_like(x) for x in self._ora)
        self.t = 0

    def leggi(self, i=None):
        if i is not None:
            return self._ora[i].copy()
        return tuple(x.copy() for x in self._ora)

    def _scrivi(self, impulsi):
        scritture = []
        for (i, j), valore in impulsi.items():
            if not (0 <= i < len(self.strati) and 0 <= j < self.strati[i].uscite):
                raise IndexError(f"stimolo fuori dallo strato ({i}, {j})")
            x = self._ora[i]
            v = np.broadcast_to(np.asarray(valore, dtype=x.dtype), x.shape[:-1])
            if not np.isfinite(v).all():
                raise ValueError("stimolo non finito")
            scritture.append((x, j, v))
        for x, j, v in scritture:
            x[..., j] = v

    def _calcola(self, i):
        fonti = self.fonti[i]
        x = self._ora[fonti[0]]
        if len(fonti) > 1:
            x = np.concatenate([self._ora[j] for j in fonti], axis=-1)
            x.flags.writeable = False
        self.strati[i].calcola(x, self._dopo[i])

    def tick(self, impulsi=None, *, ordine=None, pool=None):
        """Applica gli stimoli, calcola tutte le destinazioni, poi pubblica t + 1."""
        if ordine is None:
            ordine = self.ordine
        else:
            ordine = tuple(ordine)
            if tuple(sorted(ordine)) != self.ordine:
                raise ValueError("l'ordine deve essere una permutazione degli strati")
        if impulsi:
            self._scrivi(impulsi)
        for x in self._ora:
            x.flags.writeable = False
        try:
            if pool is None:
                for i in ordine:
                    self._calcola(i)
            else:
                lavori = [pool.submit(self._calcola, i) for i in ordine]
                wait(lavori)  # barriera anche se un calcolo ha sollevato un'eccezione
                for lavoro in lavori:
                    lavoro.result()
        finally:
            for x in self._ora:
                x.flags.writeable = True
        self._ora, self._dopo = self._dopo, self._ora
        self.t += 1


def giro_sequenziale(strati, x, taglio=0):
    """Un giro classico a partire da un solo taglio, per il confronto sperimentale."""
    if any(getattr(s, "aggiuntivi", ()) for s in strati):
        raise ValueError("un solo taglio non determina gli ingressi degli archi aggiuntivi")
    for k in range(1, len(strati) + 1):
        s = strati[(taglio + k) % len(strati)]
        y = np.empty((*x.shape[:-1], s.uscite), dtype=x.dtype)
        s.calcola(x, y)
        x = y
    return x


def periodo_coda(traccia, massimo=16, tolleranza=1e-6):
    """Periodo candidato su almeno quattro ripetizioni, 0 se non lo si osserva."""
    x = np.asarray(traccia)
    for p in range(1, min(massimo, len(x) // 4) + 1):
        if np.max(np.abs(x[-4*p:-p] - x[-3*p:])) <= tolleranza:
            return p
    return 0
