"""Esperimento 08 · Propagazione sincrona. Eseguire con python3 -m experiments.exp08_sync."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from time import perf_counter_ns

import numpy as np

from nucleo.anello import Anello, Denso, giro_sequenziale, periodo_coda


DIM = (5, 10, 10, 10)  # l'ultimo arco torna allo strato di 5


def trasporto(guadagno=1.0, dim=DIM):
    """Un anello lineare che conserva le prime cinque coordinate in ogni passaggio."""
    return tuple(Denso(np.eye(n, dim[i - 1]) * guadagno, np.zeros(n), None)
                 for i, n in enumerate(dim))


def casuale(rng, dim=DIM, dtype=np.float64):
    return tuple(Denso(rng.normal(0, 1.2 / np.sqrt(dim[i - 1]), (n, dim[i - 1])).astype(dtype),
                       rng.normal(0, 0.1, n).astype(dtype)) for i, n in enumerate(dim))


def propagazione():
    print("Impulso unitario al taglio A, secondo impulso in C al tick 1")
    print(" tick       A       B       C       D")
    a = Anello(trasporto())
    for t in range(8):
        a.tick({0: {(0, 0): 1}, 1: {(2, 0): -0.5}}.get(t))
        print(f"{a.t:5d} " + "".join(f"{x[0]:8.2f}" for x in a.leggi()))
    print("Distanza dopo un impulso (norma dell'intero stato) e periodo della coda")
    for g in (0.8, 1.0, -1.0):
        a = Anello(trasporto(g))
        storia = []
        for t in range(128):
            a.tick({(0, 0): 1} if t == 0 else None)
            storia.append(np.concatenate(a.leggi()))
        dist = np.linalg.norm(storia, axis=1)
        print(f"  guadagno {g:+.1f} · tick 1, 4, 16, 128 " +
              " ".join(f"{dist[i-1]:.3g}" for i in [1, 4, 16, 128]) +
              f" · periodo candidato {periodo_coda(storia)}")


def confronto(seme, giri=40):
    """Confronta tutti i tagli. Ogni L tick ripassa una volta ciascuna storia.

    All'inizio di ciascun giro si scrive una coordinata diversa su ogni taglio.
    L'esecuzione sequenziale di riferimento fa un giro separato per ogni storia.
    """
    rng = np.random.default_rng(seme)
    strati = casuale(rng)
    prima = [rng.uniform(-1, 1, n) for n in DIM]
    n = len(strati)
    a, b = Anello(strati, prima), Anello(strati, prima)
    c = Anello(strati[1:] + strati[:1], prima[1:] + prima[:1])
    e_giro = e_ordine = e_taglio = 0.0
    for _ in range(giri):
        impulsi = {}
        for i, x in enumerate(prima):
            j = int(rng.integers(len(x)))
            x[j] = impulsi[i, j] = rng.uniform(-1, 1)
        prima = [giro_sequenziale(strati, x, i) for i, x in enumerate(prima)]
        for t in range(n):
            stim = impulsi if t == 0 else {}
            a.tick(stim)
            b.tick(stim, ordine=rng.permutation(n))
            c.tick({((i - 1) % n, j): v for (i, j), v in stim.items()})
            for i, x in enumerate(a.leggi()):
                e_ordine = max(e_ordine, np.max(np.abs(x - b.leggi(i))))
                e_taglio = max(e_taglio, np.max(np.abs(x - c.leggi((i - 1) % n))))
        for x, y in zip(prima, a.leggi()):
            e_giro = max(e_giro, np.max(np.abs(x - y)))
    return e_giro, e_ordine, e_taglio


def comunicazione(peso, ordine=None):
    """Due bit consecutivi in A. Al tick 4 si legge solo A, senza storia esterna.

    D legge C e, se il peso vale uno, anche B nella stessa fotografia. A peso
    zero il secondo bit non ha un cammino che arrivi in tempo alla sonda.
    """
    strati = [Denso(np.ones((1, 2)), np.zeros(1), None),
              Denso(np.ones((1, 1)), np.zeros(1), None),
              Denso(np.ones((1, 1)), np.zeros(1), None),
              Denso(np.array([[1., peso], [-1., -peso]]), -np.ones(2),
                    relu, aggiuntivi=(-2,))]
    bit = np.array([[-1, -1], [-1, 1], [1, -1], [1, 1]])
    a = Anello(strati, [np.zeros((4, s.uscite)) for s in strati])
    for t in range(4):
        a.tick({(0, 0): bit[:, t]} if t < 2 else None, ordine=ordine)
    return a.leggi(0)[:, 0], bit[:, 0] == bit[:, 1]


def relu(x, out):
    np.maximum(x, 0, out=out)


def benchmark(lato=1536, tick=150):
    """BLAS a un thread per strato. Traffico logico e copia RAM sono misure distinte."""
    strati = casuale(np.random.default_rng(42), (lato,) * 4, np.float32)
    pesi = sum(s.W.nbytes + s.b.nbytes for s in strati)
    vettori = 2 * len(strati) * lato * np.dtype(np.float32).itemsize
    operazioni = 2 * len(strati) * lato**2
    print(f"4 strati di {lato} · float32 · {pesi} B di pesi e bias · {vettori} B di attivazioni")
    print("thread    tick/s   p50 µs   p95 µs   GFLOP/s   GB/s logici   fattore")
    riferimento = None
    for lavoratori in (1, 2, 4):
        a = Anello(strati, dtype=np.float32)
        tempi = []
        with ThreadPoolExecutor(max_workers=lavoratori) as pool:
            for t in range(tick + 10):
                inizio = perf_counter_ns()
                a.tick(pool=pool if lavoratori > 1 else None)
                if t >= 10:
                    tempi.append((perf_counter_ns() - inizio) * 1e-9)
        if riferimento is None:
            riferimento, stato = np.mean(tempi), a.leggi()
        else:
            for x, y in zip(stato, a.leggi()):
                np.testing.assert_array_equal(x, y)
        media = np.mean(tempi)
        p50, p95 = np.percentile(tempi, [50, 95]) * 1e6
        print(f"{lavoratori:6d} {1/media:9.1f} {p50:8.1f} {p95:8.1f} "
              f"{operazioni/media/1e9:9.1f} {(pesi+vettori)/media/1e9:13.1f} {riferimento/media:8.2f}×")
    x = np.ones(16 * 1024**2, dtype=np.float32)
    y = np.empty_like(x)
    np.copyto(y, x)
    inizio = perf_counter_ns()
    for _ in range(10):
        np.copyto(y, x)
    print(f"Copia sequenziale di 64 MiB (lettura + scrittura) {20*x.nbytes/(perf_counter_ns()-inizio):.2f} GB/s")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--benchmark", action="store_true")
    args = parser.parse_args()
    propagazione()
    errori = np.max([confronto(i) for i in range(20)], axis=0)
    print("20 semi × 40 giri · scarto massimo per giro, ordine e rotazione", errori)
    np.testing.assert_allclose(errori, 0, atol=1e-12)
    for peso in (0, 1):
        risultati, attesi = comunicazione(peso)
        print(f"Accordo tra due fasi · peso B → D = {peso} · {np.sum(risultati == attesi)}/4")
    if args.benchmark:
        benchmark()


if __name__ == "__main__":
    main()
