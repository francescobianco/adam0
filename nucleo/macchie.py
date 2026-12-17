"""Macchie: alterazioni replicabili a tampone dei pesi di una rete chiusa.

Si macchia una copia del modello congelato e la si mette alla prova. Il processo C
riceve solo un file di pesi: non sa nulla delle macchie.

Le matrici W1 (nascosti × stato) e W2 (stato × nascosti) si guardano come superfici:
riga = neurone di destinazione, colonna = neurone di origine. L'ordine dei neuroni è
quello del file dei pesi, che raggruppa i neuroni per funzione.

Una macchia ha un centro (matrice, riga, colonna), un raggio r in neuroni e una
magnitudo m. Tocca le celle del disco di², dj² con di² + dj² ≤ r². A ogni cella somma
un valore gaussiano di deviazione m · s, dove s è la mediana dei |pesi| non nulli della
matrice. Con `solo_esistenti` tocca solo i pesi già presenti, altrimenti crea anche
connessioni nuove. Le macchie che si sovrappongono si sommano.

La copertura è la frazione delle celle di tutta la rete toccate da almeno una macchia.
Un insieme di macchie è replicabile dal seme. Il rumore di ogni macchia si estrae dal
suo seme derivato, quindi ciascuna si può riapplicare da sola.
"""
import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

MATRICI = ("W1", "W2")


@dataclass
class Pesi:
    testa: list                       # righe prima di W1, invariate
    forme: dict                       # nome → (righe, colonne)
    terne: dict                       # nome → (righe, colonne, valori)
    sezioni: dict = field(default_factory=dict)  # B1, B2, NASCITA, coda: testo invariato

    def scala(self, nome):
        # Mediana: nel nucleo pochi pesi da 1000 falserebbero la media.
        return float(np.median(np.abs(self.terne[nome][2])))

    def densa(self, nome):
        r, c, v = self.terne[nome]
        W = np.zeros(self.forme[nome])
        np.add.at(W, (r, c), v)
        return W


def leggi(percorso):
    righe = Path(percorso).read_text().splitlines()
    i = 0
    testa = []
    n = h = None
    while not righe[i].startswith("W1 "):
        testa.append(righe[i])
        if righe[i].startswith("STATO "):
            n = int(righe[i].split()[1])
        if righe[i].startswith("NASCOSTI "):
            h = int(righe[i].split()[1])
        i += 1
    forme = {"W1": (h, n), "W2": (n, h)}
    terne, sezioni = {}, {}
    nomi_dopo = {"W1": "B1", "W2": "B2"}
    for nome in MATRICI:
        nnz = int(righe[i].split()[1])
        i += 1
        if righe[i].startswith("#"):
            i += 1
        a = np.array([r.split() for r in righe[i:i + nnz]], dtype=float).reshape(-1, 3)
        terne[nome] = (a[:, 0].astype(int), a[:, 1].astype(int), a[:, 2])
        i += nnz
        inizio = i
        while i < len(righe) and not righe[i].startswith("W2 "):
            i += 1
        sezioni[nomi_dopo[nome]] = righe[inizio:i]
    return Pesi(testa, forme, terne, sezioni)


def scrivi(p, percorso):
    out = list(p.testa)
    for nome in MATRICI:
        r, c, v = p.terne[nome]
        ordine = np.lexsort((c, r))
        out.append(f"{nome} {len(v)}")
        out.append("# riga colonna peso")
        out.extend(f"{a} {b} {x!r}" for a, b, x in zip(r[ordine], c[ordine], v[ordine].tolist()))
        out.extend(p.sezioni["B1" if nome == "W1" else "B2"])
    Path(percorso).write_text("\n".join(out) + "\n")


def disco(raggio):
    d = np.arange(-raggio, raggio + 1)
    di, dj = np.meshgrid(d, d, indexing="ij")
    tieni = di ** 2 + dj ** 2 <= raggio ** 2
    return np.stack([di[tieni], dj[tieni]], axis=1)


@dataclass(frozen=True)
class Macchie:
    """Un insieme replicabile. centri: (k, 3) con matrice (0 = W1, 1 = W2), riga, colonna.

    Il rumore della macchia k è la riga k di una matrice gaussiana (k, celle del disco)
    estratta dal seme, a cui si applica la magnitudo. Riapplicare una macchia da sola
    dà esattamente lo stesso contributo.
    """
    centri: np.ndarray
    raggio: int
    magnitudo: float
    seme: int
    solo_esistenti: bool = False

    def salva(self, percorso):
        Path(percorso).write_text(json.dumps({
            "raggio": self.raggio, "magnitudo": self.magnitudo, "seme": self.seme,
            "solo_esistenti": self.solo_esistenti, "centri": self.centri.tolist()}))

    @classmethod
    def carica(cls, percorso):
        d = json.loads(Path(percorso).read_text())
        return cls(np.array(d.pop("centri"), dtype=int).reshape(-1, 3), **d)

    def rumore(self):
        D = disco(self.raggio)
        return np.random.default_rng([self.seme, 2]).standard_normal((len(self.centri), len(D)))

    def celle(self, p):
        """Per ogni matrice: indice della macchia, riga, colonna e posizione nel disco."""
        D = disco(self.raggio)
        out = {}
        for m, nome in enumerate(MATRICI):
            k = np.flatnonzero(self.centri[:, 0] == m)
            R, C = p.forme[nome]
            ii = (self.centri[k, 1][:, None] + D[None, :, 0]).ravel()
            jj = (self.centri[k, 2][:, None] + D[None, :, 1]).ravel()
            kk = np.repeat(k, len(D))
            qq = np.tile(np.arange(len(D)), len(k))
            ok = (ii >= 0) & (ii < R) & (jj >= 0) & (jj < C)
            if self.solo_esistenti:
                ok &= np.isin(np.where(ok, ii * C + jj, -1), _presenti(p, nome))
            out[nome] = (kk[ok], ii[ok], jj[ok], qq[ok])
        return out

    def applica(self, p, sole=None, zona=None):
        """Nuovi pesi. sole: indici delle macchie da applicare, tutte se None.

        zona: funzione (matrice, righe, colonne) → maschera; la macchia tocca solo quelle celle.
        """
        z = self.rumore()
        terne = {}
        for nome, (kk, ii, jj, qq) in self.celle(p).items():
            tieni = np.ones(len(kk), dtype=bool)
            if sole is not None:
                tieni &= np.isin(kk, sole)
            if zona is not None:
                tieni &= zona(nome, ii, jj)
            kk, ii, jj, qq = kk[tieni], ii[tieni], jj[tieni], qq[tieni]
            r, c, v = p.terne[nome]
            r = np.concatenate([r, ii])
            c = np.concatenate([c, jj])
            v = np.concatenate([v, z[kk, qq] * self.magnitudo * p.scala(nome)])
            # Somma i duplicati: il peso esistente più il rumore di ogni macchia che lo tocca.
            C = p.forme[nome][1]
            chiave, inv = np.unique(r * C + c, return_inverse=True)
            somma = np.zeros(len(chiave))
            np.add.at(somma, inv, v)
            terne[nome] = (chiave // C, chiave % C, somma)
        return Pesi(p.testa, p.forme, terne, p.sezioni)

    def copertura(self, p):
        aree = area(p, self.solo_esistenti)
        celle = self.celle(p)
        toccate = sum(len(np.unique(ii * p.forme[n][1] + jj)) for n, (_, ii, jj, _) in celle.items())
        return toccate / sum(aree.values())


def _presenti(p, nome):
    r, c, _ = p.terne[nome]
    return np.unique(r * p.forme[nome][1] + c)


def area(p, solo_esistenti=False):
    if solo_esistenti:
        return {n: len(_presenti(p, n)) for n in MATRICI}
    return {n: p.forme[n][0] * p.forme[n][1] for n in MATRICI}


def genera(p, copertura, raggio, magnitudo, seme, solo_esistenti=False):
    """Aggiunge macchie a caso finché la copertura dell'intera rete raggiunge il bersaglio.

    I centri cadono in una matrice con probabilità proporzionale alla sua area. Con
    solo_esistenti i centri sono pesi esistenti. Si ferma alla prima macchia che porta
    la copertura al bersaglio.
    """
    rng = np.random.default_rng([seme, 1])
    aree = area(p, solo_esistenti)
    totale = sum(aree.values())
    bersaglio = max(1, int(np.ceil(copertura * totale)))
    quota = np.array([aree[n] for n in MATRICI], dtype=float) / totale
    toccate = {n: np.zeros(p.forme[n][0] * p.forme[n][1], dtype=bool) for n in MATRICI}
    centri = np.zeros((0, 3), dtype=int)
    coperte = 0
    cella = len(disco(raggio))
    while coperte < bersaglio:
        B = int(np.clip(2 * (bersaglio - coperte) / cella, 16, 1 << 16))
        m = rng.choice(2, size=B, p=quota)
        nuovi = np.zeros((B, 3), dtype=int)
        nuovi[:, 0] = m
        for k, nome in enumerate(MATRICI):
            sel = m == k
            if solo_esistenti:
                r, c, _ = p.terne[nome]
                q = rng.integers(len(r), size=sel.sum())
                nuovi[sel, 1], nuovi[sel, 2] = r[q], c[q]
            else:
                nuovi[sel, 1] = rng.integers(p.forme[nome][0], size=sel.sum())
                nuovi[sel, 2] = rng.integers(p.forme[nome][1], size=sel.sum())
        lotto = Macchie(nuovi, raggio, magnitudo, seme, solo_esistenti).celle(p)
        # Celle nuove attribuite alla prima macchia del lotto che le tocca.
        prima = np.zeros(B, dtype=int)
        chiavi = {}
        for nome, (kk, ii, jj, _) in lotto.items():
            key = ii * p.forme[nome][1] + jj
            libere = ~toccate[nome][key]
            kk, key = kk[libere], key[libere]
            ordine = np.argsort(kk, kind="stable")
            key_u, idx = np.unique(key[ordine], return_index=True)
            np.add.at(prima, kk[ordine][idx], 1)
            chiavi[nome] = (key_u, kk[ordine][idx])
        cumul = coperte + np.cumsum(prima)
        fine = int(np.searchsorted(cumul, bersaglio)) + 1 if cumul[-1] >= bersaglio else B
        for nome, (key_u, chi) in chiavi.items():
            toccate[nome][key_u[chi < fine]] = True
        coperte = int(cumul[fine - 1])
        centri = np.concatenate([centri, nuovi[:fine]])
    return Macchie(centri, raggio, magnitudo, seme, solo_esistenti), coperte / totale
