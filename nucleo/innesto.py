"""Circuito congelato. Tutte le operazioni avvengono nel processo dell'anello."""
from dataclasses import dataclass

import numpy as np

from . import donatore


@dataclass(frozen=True)
class MLP:
    down: np.ndarray
    gate: np.ndarray
    up: np.ndarray
    norm: np.ndarray
    eps: float = 1e-6

    def __post_init__(self):
        if (self.gate.ndim != 2 or not self.gate.size or self.gate.shape != self.up.shape or
                self.gate.T.shape != self.down.shape or self.norm.shape != (self.d,) or
                not np.isfinite(self.eps) or self.eps <= 0):
            raise ValueError("dimensioni o epsilon non validi per RMSNorm e SwiGLU")
        for w in (self.down, self.gate, self.up, self.norm):
            if w.dtype != np.float32 or not np.isfinite(w).all():
                raise ValueError("servono pesi FP32 finiti")
            w.flags.writeable = False

    @property
    def d(self):
        return self.down.shape[0]

    @classmethod
    def qwen(cls, percorso=donatore.ARCHIVIO):
        return cls(*donatore.tensori(percorso), eps=float(donatore.PROVENIENZA["eps"]))

    def casuale(self, rng):
        """Stessa architettura. Gaussiana con i momenti di ogni matrice e gamma permutato."""
        def matrice(w):
            return rng.standard_normal(w.shape, dtype=np.float32) * w.std() + w.mean()

        return MLP(matrice(self.down), matrice(self.gate), matrice(self.up),
                   rng.permutation(self.norm), self.eps)

    def __call__(self, x):
        x = np.asarray(x, dtype=np.float32)
        if x.ndim == 0 or x.shape[-1] != self.d:
            raise ValueError("ingresso del circuito di dimensione errata")
        x = x / np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + self.eps) * self.norm
        gate = x @ self.gate.T
        with np.errstate(over="ignore"):  # SiLU tende a zero per argomenti molto negativi
            gate /= 1 + np.exp(-gate)
        return (gate * (x @ self.up.T)) @ self.down.T


def proiezioni(rng, d):
    """Interfaccia 7 → d → 3 e campioni di calibrazione comuni ai due donatori."""
    ingresso = rng.standard_normal((7, d), dtype=np.float32) / np.float32(np.sqrt(7))
    uscita = rng.standard_normal((d, 3), dtype=np.float32) / np.float32(np.sqrt(d))
    esempi = rng.uniform(-1, 1, (512, 7)).astype(np.float32)
    esempi[:, 2] = rng.integers(2, size=len(esempi))
    esempi[:, 6] = 1
    return ingresso, uscita, esempi


def base(x):
    """Tre neuroni dell'ospite con perdita e due afferenze sensoriali."""
    y = 0.8 * x[..., 3:6]
    y[..., :2] += 0.45 * x[..., :2]
    return y


@dataclass
class Innesto:
    """Memoria del corpo. La sola interfaccia di uscita può essere calibrata fuori linea.

    Lo stato ricorrente z appartiene all'anello. L'ablazione interrompe solo il ramo
    donatore, senza cancellare z. Il ramo disconnesso viene comunque calcolato nelle prove
    a parità di budget.
    """
    circuito: MLP
    A: np.ndarray
    B: np.ndarray
    attivo: bool = True

    @classmethod
    def prepara(cls, circuito, progetto, adattivo):
        A, B, x = progetto
        h = circuito(x @ A)
        # Compito locale di scrittura. Su evento memorizza i due carichi e la
        # concordanza dei segni. In assenza di eventi rinforza la memoria.
        c, r = np.tanh(4 * x[:, :2]).T
        obiettivo = np.where(x[:, 2:3] > 0, np.stack((c, r, c*r), axis=1), 1.4 * x[:, 3:6])
        delta = obiettivo - base(x)
        # Stessa calibrazione per tutti. Il ramo fisso usa solo una scala RMS
        # non supervisionata per compensare differenze di ampiezza tra i donatori.
        fisso = B * (0.6 / np.sqrt(np.mean((h @ B)**2, axis=0) + 1e-8))
        gram = h @ h.T
        gram.flat[::len(x)+1] += 1e-4 * np.mean(np.diag(gram)) + 1e-7
        adattato = h.T @ np.linalg.solve(gram.astype(np.float64), delta).astype(np.float32)
        return cls(circuito, A, adattato if adattivo else fisso)

    def contributo(self, x):
        y = self.circuito(x @ self.A) @ self.B
        return y if self.attivo else np.zeros_like(y)


def percezione(cpu, ram, evento, z, innesto):
    """Un solo arco. Tutti gli argomenti appartengono alla stessa fotografia."""
    x = np.empty((*z.shape[:-1], 7), dtype=np.float32)
    x[..., 0] = 2 * cpu - 1
    x[..., 1] = 2 * ram - 1
    x[..., 2] = evento
    x[..., 3:6] = z
    x[..., 6] = 1
    y = base(x)
    if innesto is not None:
        y += innesto.contributo(x)
    return np.tanh(y)
