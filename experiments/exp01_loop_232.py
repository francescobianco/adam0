"""
Adam0 - Esperimento 01: rete 2-3-2 chiusa ad anello, chiusura diretta vs incrociata.

Rete:      y = f_W(x) = tanh(W2 @ tanh(W1 @ x + b1) + b2)     x, y in R^2, hidden in R^3
Anello:    x_0 = input,   y_t = f(x_t),   x_{t+1} = P @ y_t
  - chiusura diretta   P = I  (O1->I1, O2->I2)
  - chiusura incrociata P = S  (O1->I2, O2->I1),  S = [[0,1],[1,0]]

Domanda: dati i pesi W della rete diretta, esistono pesi W' della rete incrociata
tale che, a parità di input, la sequenza di output sia la stessa?

Si verificano tre formulazioni:
  A) costruzione esatta "permuta le uscite":   W2' = S W2, b2' = S b2
     -> stessi input interni e stessi hidden a ogni iterazione, uscite con etichette scambiate.
  B) costruzione esatta "permuta gli ingressi": W1' = W1 S
     -> uscite identiche neurone per neurone, ma l'input va dato scambiato (S x_0).
  C) versione stretta: stesso x_0, stesso O1 e stesso O2 a ogni t.
     Non c'è costruzione chiusa: si cercano W' numericamente e si misura l'errore.
"""
import argparse

import numpy as np
from scipy.optimize import least_squares

I2 = np.eye(2)
S = np.array([[0.0, 1.0], [1.0, 0.0]])


# ---------------------------------------------------------------- rete
def unpack(theta):
    W1 = theta[0:6].reshape(3, 2)
    b1 = theta[6:9]
    W2 = theta[9:15].reshape(2, 3)
    b2 = theta[15:17]
    return W1, b1, W2, b2


def pack(W1, b1, W2, b2):
    return np.concatenate([W1.ravel(), b1, W2.ravel(), b2])


def forward(theta, x):
    W1, b1, W2, b2 = unpack(theta)
    h = np.tanh(W1 @ x + b1)
    return np.tanh(W2 @ h + b2), h


def run_loop(theta, x0, P, T):
    """Evoluzione dell'anello: ritorna output (T,2), hidden (T,3), input (T,2)."""
    x = np.asarray(x0, float)
    ys, hs, xs = [], [], []
    for _ in range(T):
        y, h = forward(theta, x)
        xs.append(x); hs.append(h); ys.append(y)
        x = P @ y
    return np.array(ys), np.array(hs), np.array(xs)


# ---------------------------------------------------------------- costruzioni esatte
def crossed_from_direct_relabel_outputs(theta):
    W1, b1, W2, b2 = unpack(theta)
    return pack(W1, b1, S @ W2, S @ b2)


def crossed_from_direct_relabel_inputs(theta):
    W1, b1, W2, b2 = unpack(theta)
    return pack(W1 @ S, b1, W2, b2)


# ---------------------------------------------------------------- versione stretta
def fit_strict(theta, x0, T_fit, restarts, rng):
    """Cerca W' tale che l'anello incrociato riproduca O1(t), O2(t) con lo stesso x0.

    Basta che g(x0)=y_0 e g(S y_{t-1})=y_t: se g interpola questi punti,
    per induzione l'anello incrociato ripercorre esattamente la stessa orbita.
    """
    y_dir, _, _ = run_loop(theta, x0, I2, T_fit)
    X = np.vstack([x0, (S @ y_dir[:-1].T).T])  # input che l'anello incrociato vedrà
    Y = y_dir

    def resid(th):
        W1, b1, W2, b2 = unpack(th)
        H = np.tanh(X @ W1.T + b1)
        return (np.tanh(H @ W2.T + b2) - Y).ravel()

    best = None
    starts = [crossed_from_direct_relabel_inputs(theta)] + [
        rng.normal(0, 1.5, 17) for _ in range(restarts)
    ]
    for th0 in starts:
        r = least_squares(resid, th0, method="lm", max_nfev=4000)
        if best is None or r.cost < best.cost:
            best = r
    return best.x


def max_err(a, b):
    return float(np.max(np.abs(a - b)))


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--trials", type=int, default=200)
    ap.add_argument("--T", type=int, default=200, help="iterazioni dell'anello")
    ap.add_argument("--T-fit", type=int, default=40, help="iterazioni usate nella ricerca stretta")
    ap.add_argument("--strict-trials", type=int, default=30)
    ap.add_argument("--scale", type=float, default=2.0, help="deviazione std dei pesi")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    rng = np.random.default_rng(a.seed)

    errA_hidden = errA_out = 0.0
    naive, errB, chaotic = [], [], []
    for _ in range(a.trials):
        th = rng.normal(0, a.scale, 17)
        x0 = rng.uniform(-1, 1, 2)
        y_d, h_d, x_d = run_loop(th, x0, I2, a.T)

        # A: stessi x0, uscite permutate
        y_a, h_a, x_a = run_loop(crossed_from_direct_relabel_outputs(th), x0, S, a.T)
        errA_hidden = max(errA_hidden, max_err(h_a, h_d), max_err(x_a, x_d))
        errA_out = max(errA_out, max_err(y_a, y_d @ S.T))

        # B: input scambiato, uscite identiche
        y_b, _, _ = run_loop(crossed_from_direct_relabel_inputs(th), S @ x0, S, a.T)
        e = np.abs(y_b - y_d).max(axis=1)
        errB.append(e.max())
        if e.max() > 1e-9:  # di solito: arrotondamento 1e-16 amplificato da un'orbita caotica
            chaotic.append((int(np.argmax(e > 0)), float(e[np.argmax(e > 0)]), int(np.argmax(e > 1e-3))))

        # riferimento: stessi pesi, solo chiusura cambiata
        y_n, _, _ = run_loop(th, x0, S, a.T)
        naive.append(max_err(y_n, y_d))

    print(f"== {a.trials} reti casuali, {a.T} iterazioni, pesi ~ N(0,{a.scale}) ==")
    print(f"stessi pesi, chiusura cambiata     : errore medio {np.mean(naive):.3f}  (le evoluzioni divergono)")
    print(f"A) W2'=S W2, b2'=S b2  stato/hidden: errore max {errA_hidden:.1e}")
    print(f"A)                     O1'=O2,O2'=O1: errore max {errA_out:.1e}")
    errB = np.array(errB)
    print(f"B) W1'=W1 S, input S x0, O' = O    : esatte (<1e-9) {np.sum(errB < 1e-9)}/{a.trials}")
    for t0, e0, t3 in chaotic:
        print(f"   orbita caotica: primo scarto {e0:.0e} a t={t0} (arrotondamento), supera 1e-3 a t={t3}")

    print(f"\n== C) versione stretta: stesso x0, stessi O1,O2 ({a.strict_trials} reti) ==")
    print(f"   fit su {a.T_fit} iterazioni, verifica su {a.T}")
    print("   trial  err_fit   err_verifica  tipo orbita diretta")
    ok = 0
    for i in range(a.strict_trials):
        th = rng.normal(0, a.scale, 17)
        x0 = rng.uniform(-1, 1, 2)
        y_d, _, _ = run_loop(th, x0, I2, a.T)
        thc = fit_strict(th, x0, a.T_fit, restarts=8, rng=rng)
        y_c, _, _ = run_loop(thc, x0, S, a.T)
        e_fit = max_err(y_c[: a.T_fit], y_d[: a.T_fit])
        e_all = max_err(y_c, y_d)
        tail = y_d[-20:]
        kind = "punto fisso" if np.ptp(tail, axis=0).max() < 1e-6 else (
            "ciclo-2" if max_err(tail[2:], tail[:-2]) < 1e-6 else "altro")
        ok += e_all < 1e-3
        print(f"   {i:5d}  {e_fit:.1e}  {e_all:.1e}       {kind}")
    print(f"   riprodotte entro 1e-3 su tutto l'orizzonte: {ok}/{a.strict_trials}")


if __name__ == "__main__":
    main()
