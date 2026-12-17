"""
Adam0 - Esperimento 03: dove si taglia l'anello è arbitrario.

Nella 2-3-2 chiusa lo strato d'ingresso è solo una copia dell'uscita: l'anello vero ha due
gruppi di neuroni, O (2) e H (3).

        W1,b1
    O ────────► H
    ▲           │
    └───────────┘
        W2,b2

  - tagliato su O: rete 2-3-2   o_t = tanh(W2 tanh(W1 o_{t-1} + b1) + b2)
  - tagliato su H: rete 3-2-3   h_t = tanh(W1 tanh(W2 h_{t-1} + b2) + b1)

Tesi: con gli stessi pesi e lo stato iniziale corrispondente, h_0 = tanh(W1 x0 + b1),
la 3-2-3 produce esattamente la serie di H della 2-3-2, e il suo strato nascosto
ripercorre la serie di O. Quello che chiamiamo input e output dipende solo dal punto di
taglio.
"""
import argparse

import numpy as np

from exp01_loop_232 import I2, run_loop, unpack
from exp02_strict_chaotic import lyapunov


def run_loop_323(W1, b1, W2, b2, h0, T):
    """Anello tagliato su H: ritorna uscite (H) e nascosti (O) della 3-2-3."""
    h = np.asarray(h0, float)
    hs, os_ = [], []
    for _ in range(T):
        o = np.tanh(W2 @ h + b2)
        hs.append(h)
        os_.append(o)
        h = np.tanh(W1 @ o + b1)
    return np.array(hs), np.array(os_)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--trials", type=int, default=200)
    ap.add_argument("--T", type=int, default=300)
    ap.add_argument("--scale", type=float, default=3.0)
    ap.add_argument("--seed", type=int, default=3)
    a = ap.parse_args()
    rng = np.random.default_rng(a.seed)

    worst = worst_chaos = 0.0
    n_chaos = 0
    for _ in range(a.trials):
        th = rng.normal(0, a.scale, 17)
        x0 = rng.uniform(-1, 1, 2)
        W1, b1, W2, b2 = unpack(th)

        o_232, h_232, _ = run_loop(th, x0, I2, a.T)          # 2-3-2 letta su O
        h0 = np.tanh(W1 @ x0 + b1)                           # stato iniziale corrispondente
        h_323, o_323 = run_loop_323(W1, b1, W2, b2, h0, a.T)  # 3-2-3 letta su H

        e = max(np.abs(h_323 - h_232).max(), np.abs(o_323 - o_232).max())
        worst = max(worst, e)
        if lyapunov(th, x0) > 0.02:
            n_chaos += 1
            worst_chaos = max(worst_chaos, e)

    print(f"== {a.trials} reti casuali, {a.T} passi, pesi ~ N(0,{a.scale}) ==")
    print(f"errore max tra 2-3-2 (taglio su O) e 3-2-3 (taglio su H): {worst:.1e}")
    print(f"di cui reti con Lyapunov stimato > 0,02: {n_chaos}, errore max su di esse: {worst_chaos:.1e}")


if __name__ == "__main__":
    main()
