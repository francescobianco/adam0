"""
Adam0 - Esperimento 06: la memoria dei numeri digitati.

Un umano digita cifre da 0 a 9, una alla volta. A ogni input la rete chiusa accende una luce:
    ROSSO  se la cifra era già stata inserita in uno dei 3 input precedenti
    GIALLO se era stata inserita in uno dei 10 input precedenti (ma non negli ultimi 3)
    VERDE  se non era mai stata inserita, o solo più di 10 input fa
La luce parte piena e si spegne gradualmente, un livello per giro dell'anello: ogni input
produce un piccolo racconto TRONCABILE (la luce che sfuma), poi la rete tace. Il registro
dei numeri invece resta: è la MEMORIA.

L'input SOVRASCRIVE solo 11 neuroni (la cifra e il flag "nuovo input"). Tutto il resto
dello stato sopravvive agli input: è memoria strutturale (91%).

Stato dell'anello (strato di taglio, n = 124), percettroni 0/1:
    X[10]     cifra digitata (one-hot)               <- scritto dall'input
    F         flag "nuovo input"                     <- scritto dall'input
    M[10x10]  registro: M[v,k] = "v inserita k+1 input fa"   memoria latente
    C[3]      colore della luce (R, G, V)            <- letto (memoria visibile)
    L[10]     luminosità, codice a termometro        <- letto (memoria visibile)

Regole (un neurone nascosto per ciascuna, pesi costruiti, nessun addestramento):
    senza input (F=0): il registro resta fermo, la luce perde un livello
    con input (F=1):   si classifica la cifra col registro VECCHIO, poi il registro
                       scorre di un input (k -> k+1, k=9 si dimentica) e M[cifra,0] si accende
"""
import argparse

import numpy as np

N_DIG, N_AGE, N_LEV = 10, 10, 10
iX, iF = 0, 10
iM = 11
iC = iM + N_DIG * N_AGE          # 111
iL = iC + 3                      # 114
N_STATE = iL + N_LEV             # 124
COLORS = ["rosso", "giallo", "verde"]
RED_WINDOW, YELLOW_WINDOW = 3, 10

REGIONS = {"X": (iX, N_DIG), "F": (iF, 1), "M": (iM, N_DIG * N_AGE), "C": (iC, 3), "L": (iL, N_LEV)}
WRITTEN = ["X", "F"]


def m(v, k):
    return iM + v * N_AGE + k


def step(z):
    return (z > 0).astype(float)


def build_network():
    rows, bias, outs, labels = [], [], [], []

    def hidden(lits, targets, label):
        w = np.zeros(N_STATE)
        n_pos = 0
        for i, sgn in lits:
            w[i] += sgn
            n_pos += sgn > 0
        rows.append(w)
        bias.append(-(n_pos - 0.5))
        outs.append(targets)
        labels.append(label)

    for v in range(N_DIG):
        for k in range(N_AGE):
            hidden([(m(v, k), +1), (iF, -1)], [m(v, k)], f"registro fermo: {v} inserito {k + 1} input fa")
            if k + 1 < N_AGE:
                hidden([(m(v, k), +1), (iF, +1)], [m(v, k + 1)], f"nuovo input: {v} ora è {k + 2} input fa")
        hidden([(iX + v, +1), (iF, +1)], [m(v, 0)], f"scrivo nel registro: {v} inserito adesso")

        for k in range(RED_WINDOW):
            hidden([(iX + v, +1), (iF, +1), (m(v, k), +1)], [iC + 0],
                   f"{v} c'era {k + 1} input fa → ROSSO")
        for k in range(RED_WINDOW, YELLOW_WINDOW):
            lits = [(iX + v, +1), (iF, +1), (m(v, k), +1)] + [(m(v, j), -1) for j in range(RED_WINDOW)]
            hidden(lits, [iC + 1], f"{v} c'era {k + 1} input fa, non negli ultimi 3 → GIALLO")
        lits = [(iX + v, +1), (iF, +1)] + [(m(v, j), -1) for j in range(N_AGE)]
        hidden(lits, [iC + 2], f"{v} non c'è negli ultimi 10 input → VERDE")

    hidden([(iF, +1)], [iL + j for j in range(N_LEV)], "nuovo input: luce al massimo")
    for j in range(N_LEV - 1):
        hidden([(iL + j + 1, +1), (iF, -1)], [iL + j], f"la luce sfuma: livello {j + 2} → {j + 1}")
    for c in range(3):
        hidden([(iC + c, +1), (iL + 1, +1), (iF, -1)], [iC + c], f"la luce resta {COLORS[c]} finché è accesa")

    W1, b1 = np.array(rows), np.array(bias)
    W2 = np.zeros((N_STATE, len(rows)))
    for k, targets in enumerate(outs):
        for i in targets:
            W2[i, k] = 1.0
    b2 = np.full(N_STATE, -0.5)
    return (W1, b1, W2, b2), labels


def loop_step(net, s):
    W1, b1, W2, b2 = net
    h = step(W1 @ s + b1)
    return step(W2 @ h + b2), h


def write_input(s, digit):
    """L'input sovrascrive SOLO X e F: tutto il resto è memoria."""
    s = s.copy()
    s[iX:iX + N_DIG] = 0.0
    s[iX + digit] = 1.0
    s[iF] = 1.0
    return s


def read_light(s):
    lev = int(s[iL:iL + N_LEV].sum())
    on = np.flatnonzero(s[iC:iC + 3] > 0.5)
    return (COLORS[int(on[0])] if len(on) == 1 else None), lev


def reference(history, digit):
    last = history[::-1]
    if digit in last[:RED_WINDOW]:
        return "rosso"
    if digit in last[:YELLOW_WINDOW]:
        return "giallo"
    return "verde"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--inputs", type=int, default=5000)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    rng = np.random.default_rng(a.seed)
    net, labels = build_network()
    print(f"rete chiusa {N_STATE}-{net[0].shape[0]}-{N_STATE}")
    print(f"l'input scrive {iM} neuroni su {N_STATE}: memoria strutturale {100 * (N_STATE - iM) / N_STATE:.1f}%\n")

    # esempio raccontato
    s = np.zeros(N_STATE)
    history = []
    for d in [3, 7, 3, 1, 5, 9, 2, 8, 0, 4, 7, 6, 4]:
        s = write_input(s, d)
        trace = []
        for _ in range(N_LEV + 2):
            s, _ = loop_step(net, s)
            col, lev = read_light(s)
            trace.append(f"{col[0].upper() if col else '·'}{lev}")
        print(f"input {d}: atteso {reference(history, d):6s}  luce nel tempo: {' '.join(trace)}")
        history.append(d)

    # verifica su una lunga sequenza, con input che arrivano a intervalli casuali
    s, history, ok = np.zeros(N_STATE), [], 0
    for _ in range(a.inputs):
        d = int(rng.integers(N_DIG))
        s = write_input(s, d)
        s, _ = loop_step(net, s)
        col, lev = read_light(s)
        ok += col == reference(history, d) and lev == N_LEV
        history.append(d)
        for t in range(int(rng.integers(0, 15))):  # giri senza input: la luce sfuma
            s, _ = loop_step(net, s)
    print(f"\n{a.inputs} input casuali: colore corretto {ok}/{a.inputs}")


if __name__ == "__main__":
    main()
