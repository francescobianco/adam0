"""
Adam0 - Esperimento 02: versione stretta (stesso x0, stessi O1,O2) con Lyapunov positivo.

Si scelgono reti 2-3-2 con esponente di Lyapunov massimo stimato > 0,02 sulla
traiettoria diretta e si cercano pesi W' per la chiusura incrociata che riproducano
l'orbita. Anche un ciclo instabile può superare la soglia (vedi tests/test_teoria.py).

Condizione esatta: g(x0) = y_0  e  g(S y_{t-1}) = y_t  per ogni t.
Nel caos un confronto di traiettorie diverge comunque (anche B diverge per arrotondamento),
quindi la misura principale è l'errore a UN PASSO: quanto bene g mappa ogni punto
dell'orbita nel successivo, anche su punti dell'orbita non usati nella ricerca.
  - err_fit   : errore a un passo sui T_fit punti usati nella ricerca
  - err_test  : errore a un passo su 1000 punti successivi dell'orbita (mai visti)
  - t_ombra   : per quante iterazioni la traiettoria incrociata resta entro 1e-3 da quella diretta
"""
import argparse

import numpy as np
from scipy.optimize import least_squares

if __package__:
    from .exp01_loop_232 import I2, S, crossed_from_direct_relabel_inputs, run_loop, unpack
else:
    from exp01_loop_232 import I2, S, crossed_from_direct_relabel_inputs, run_loop, unpack


def lyapunov(theta, x0, n_skip=300, n=2000):
    W1, b1, W2, b2 = unpack(theta)
    x = np.asarray(x0, float)
    for _ in range(n_skip):
        x = np.tanh(W2 @ np.tanh(W1 @ x + b1) + b2)
    v, acc = np.array([1.0, 0.0]), 0.0
    for _ in range(n):
        h = np.tanh(W1 @ x + b1)
        y = np.tanh(W2 @ h + b2)
        J = (1 - y**2)[:, None] * W2 @ ((1 - h**2)[:, None] * W1)
        v = J @ v
        nv = np.linalg.norm(v)
        if nv == 0:
            return -np.inf
        acc += np.log(nv)
        v /= nv
        x = y
    return acc / n


def g_batch(th, X):
    W1, b1, W2, b2 = unpack(th)
    return np.tanh(np.tanh(X @ W1.T + b1) @ W2.T + b2)


def fit_points(X, Y, th_init, restarts, rng):
    resid = lambda th: (g_batch(th, X) - Y).ravel()
    best = None
    for th0 in [th_init] + [rng.normal(0, 2.0, 17) for _ in range(restarts)]:
        r = least_squares(resid, th0, method="lm" if Y.size >= 17 else "trf", max_nfev=6000)
        if best is None or r.cost < best.cost:
            best = r
    return best.x


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--nets", type=int, default=12)
    ap.add_argument("--scale", type=float, default=3.0)
    ap.add_argument("--T-fit", type=int, nargs="+", default=[5, 10, 20, 40, 80, 160])
    ap.add_argument("--restarts", type=int, default=12)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    rng = np.random.default_rng(a.seed)

    # 1) raccolta orbite con espansione locale media positiva
    nets, tried = [], 0
    while len(nets) < a.nets:
        tried += 1
        th = rng.normal(0, a.scale, 17)
        x0 = rng.uniform(-1, 1, 2)
        lam = lyapunov(th, x0)
        if lam > 0.02:
            nets.append((th, x0, lam))
    print(f"reti selezionate: {a.nets} su {tried} campionate (lambda > 0.02)\n")

    T_test = 1000
    T_max = max(a.T_fit)
    summary = {T: [] for T in a.T_fit}
    print(" rete  lambda   T_fit  err_fit   err_test  t_ombra")
    for k, (th, x0, lam) in enumerate(nets):
        y, _, _ = run_loop(th, x0, I2, T_max + T_test)
        X_all = np.vstack([x0, (S @ y[:-1].T).T])  # input visti dall'anello incrociato
        for T in a.T_fit:
            thc = fit_points(X_all[:T], y[:T], crossed_from_direct_relabel_inputs(th), a.restarts, rng)
            e_fit = np.abs(g_batch(thc, X_all[:T]) - y[:T]).max()
            e_test = np.abs(g_batch(thc, X_all[T:T + T_test]) - y[T:T + T_test]).max()
            yc, _, _ = run_loop(thc, x0, S, T_max + T_test)
            bad = np.abs(yc - y).max(axis=1) > 1e-3
            t_shadow = int(np.argmax(bad)) if bad.any() else len(bad)
            summary[T].append((e_fit, e_test, t_shadow))
            print(f" {k:4d}  {lam:6.3f}  {T:6d}  {e_fit:.1e}  {e_test:.1e}  {t_shadow:7d}")
        print()

    print("== mediane su tutte le reti ==")
    print(" T_fit  err_fit   err_test  t_ombra   reti con err_fit<1e-6")
    for T in a.T_fit:
        s = np.array(summary[T])
        print(f" {T:5d}  {np.median(s[:, 0]):.1e}  {np.median(s[:, 1]):.1e}  {np.median(s[:, 2]):7.0f}"
              f"   {np.sum(s[:, 0] < 1e-6)}/{len(s)}")


if __name__ == "__main__":
    main()
