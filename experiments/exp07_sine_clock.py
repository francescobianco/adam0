"""
Adam0 - Esperimento 07: generatore di sinusoide a 2 Hz indipendente dal clock.

Applicazione PERPETUA. La rete chiusa deve produrre sin(2π·2·t) in tempo REALE, qualunque
sia la velocità del clock che la fa girare. A clock lento i campioni sono pochi (la curva è
grezza), ma la sinusoide resta a 2 Hz e ampiezza ±1.

Due generatori a confronto:

  INGENUO   stato (X, Y), ruota di un angolo fisso a ogni giro, tarato per 20 giri/s.
            Non sa quanto tempo passa: la sua frequenza reale è 2 Hz · (clock / 20).

  CON TEMPO stato (DT, φ, SIN). A ogni giro l'input SOVRASCRIVE DT con il tempo reale
            trascorso dal giro precedente (secondi). La rete accumula la fase
                φ' = (φ + f·DT) mod 1          (somma pesata + percettroni a soglia)
            e legge SIN' = sin(2π·(φ + f·DT)) con un'interpolazione a tratti di ReLU.
            Il tempo entra in modo ADDITIVO perché lo stato è una fase: è la condizione
            strutturale che rende la rete indipendente dal mezzo che la fa girare.

Rete CON TEMPO: strato di taglio n = 3 (DT scritto, φ memoria latente, SIN letto).
"""
import argparse

import numpy as np

F_HZ = 2.0
NODES_PER_CYCLE = 64
MAX_DT = 2.0                       # copre clock fino a 0.5 giri/s
Z_MAX = 1.0 + F_HZ * MAX_DT        # φ + f·DT sta in [0, Z_MAX)
iDT, iPHI, iSIN = 0, 1, 2
N_STATE = 3


def build_phase_network():
    """Ritorna (W1, b1, kinds, W2, b2): kinds dice l'attivazione di ogni nascosto."""
    rows, bias, kinds, outs = [], [], [], []
    z = np.zeros(N_STATE)
    z[iPHI], z[iDT] = 1.0, F_HZ        # z = φ + f·DT

    rows.append(z.copy()); bias.append(0.0); kinds.append("relu"); outs.append({iPHI: 1.0})
    for k in range(1, int(np.ceil(Z_MAX)) + 1):                     # mod 1 con percettroni
        rows.append(z.copy()); bias.append(-float(k)); kinds.append("step"); outs.append({iPHI: -1.0})

    grid = np.arange(0, int(np.ceil(Z_MAX)) * NODES_PER_CYCLE + 1) / NODES_PER_CYCLE
    vals = np.sin(2 * np.pi * grid)
    slopes = np.diff(vals) / np.diff(grid)
    prev = 0.0
    for c, s in zip(grid[:-1], slopes):                           # sin a tratti con ReLU
        rows.append(z.copy()); bias.append(-c); kinds.append("relu"); outs.append({iSIN: s - prev})
        prev = s

    W1, b1 = np.array(rows), np.array(bias)
    W2 = np.zeros((N_STATE, len(rows)))
    for k, o in enumerate(outs):
        for i, v in o.items():
            W2[i, k] = v
    b2 = np.zeros(N_STATE)  # sin(0) = 0
    return W1, b1, np.array(kinds), W2, b2


def phase_step(net, s):
    W1, b1, kinds, W2, b2 = net
    a = W1 @ s + b1
    h = np.where(kinds == "step", (a > 0).astype(float), np.maximum(a, 0.0))
    s2 = W2 @ h + b2   # uscite lineari
    s2[iDT] = 0.0      # DT verrà riscritto dal prossimo input
    return s2, h


def write_dt(s, dt):
    s = s.copy()
    s[iDT] = float(np.clip(dt, 0.0, MAX_DT))
    return s


# ---------------------------------------------------------------- ingenuo
DESIGN_RATE = 20.0
THETA = 2 * np.pi * F_HZ / DESIGN_RATE
R_NAIVE = np.array([[np.cos(THETA), -np.sin(THETA)], [np.sin(THETA), np.cos(THETA)]])


def naive_step(s):
    return R_NAIVE @ s   # (X, Y) -> rotazione fissa; si legge Y


# ---------------------------------------------------------------- misure
def simulate(rate, seconds, jitter, rng):
    net = build_phase_network()
    s = np.zeros(N_STATE)
    nv = np.array([1.0, 0.0])
    t, ts, ys, ns, rad = 0.0, [], [], [], []
    while t < seconds:
        dt = (1.0 / rate) * (1 + jitter * rng.uniform(-1, 1))
        t += dt
        s, _ = phase_step(net, write_dt(s, dt))
        nv = naive_step(nv)
        ts.append(t); ys.append(s[iSIN]); ns.append(nv[1]); rad.append(np.hypot(*nv))
    return np.array(ts), np.array(ys), np.array(ns), np.array(rad)


def crossing_freq(ts, y):
    """Frequenza stimata dagli attraversamenti dello zero verso l'alto."""
    up = np.flatnonzero((y[:-1] < 0) & (y[1:] >= 0))
    if len(up) < 2:
        return float("nan")
    tc = ts[up] - y[up] * (ts[up + 1] - ts[up]) / (y[up + 1] - y[up])
    return (len(tc) - 1) / (tc[-1] - tc[0])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seconds", type=float, default=30.0)
    ap.add_argument("--jitter", type=float, default=0.3, help="variazione relativa casuale del periodo di clock")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    rng = np.random.default_rng(a.seed)
    W1 = build_phase_network()[0]
    print(f"rete CON TEMPO: {N_STATE}-{W1.shape[0]}-{N_STATE} · rete INGENUA: rotazione fissa tarata a {DESIGN_RATE:.0f} giri/s")
    print(f"{a.seconds:.0f} s simulati, jitter del clock ±{100 * a.jitter:.0f}%\n")
    print(" clock    campioni  | CON TEMPO: errore max  freq.    | INGENUO: freq.   deriva")
    print(" giri/s   per ciclo |            vs sin(4πt)  misurata  |          misurata  ampiezza")
    for rate in [1.0, 3.0, 5.0, 10.0, 20.0, 50.0, 200.0]:
        ts, ys, ns, rad = simulate(rate, a.seconds, a.jitter, rng)
        err = np.abs(ys - np.sin(2 * np.pi * F_HZ * ts)).max()
        print(f" {rate:6.1f}   {rate / F_HZ:7.1f}   |   {err:.1e}          {crossing_freq(ts, ys):5.2f} Hz  |"
              f"   {crossing_freq(ts, ns):6.2f} Hz   {np.abs(rad - 1).max():.0e}")
    print("\nSotto 4 giri/s (2 campioni per ciclo, limite di Nyquist) i campioni della rete CON TEMPO")
    print("sono ancora esatti, ma chi li guarda vede una frequenza sbagliata (aliasing).")


if __name__ == "__main__":
    main()
