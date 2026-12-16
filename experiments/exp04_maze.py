"""
Adam0 - Esperimento 04: una rete chiusa che racconta l'uscita da un labirinto 8x8.

Applicazione TRONCABILE: l'input istantaneo è la foto 8x8 del labirinto (pixel neri = muro);
il prodotto è la sequenza delle direzioni, che si tronca quando la rete segnala l'uscita.

I pesi NON sono addestrati: sono costruiti per ragionamento (metodo di Adam0).
La rete esegue la regola della mano destra sul muro, che in un labirinto senza anelli
trova sempre l'uscita.

Anello (neuroni a soglia, percettroni 0/1):

    stato S (N) ──W1,b1──► nascosto H (K) ──W2,b2──► stato S' (N) ─┐
        ▲                                                         │
        └─────────────────────────────────────────────────────────┘

Stato (lo "stack di input" completo che gira nell'anello):
    M[64]  labirinto, ricopiato identico a ogni giro (la rete si porta dietro la foto)
    P[64]  posizione, uno solo acceso
    D[4]   direzione in cui guarda (N, E, S, O)
    R[4]   direzione del passo appena fatto       <- neuroni monitorati
    STOP   acceso quando si è all'uscita          <- criterio di troncamento
    VOCE   neurone narratore lineare: 1..4 = N,E,S,O, 0 = silenzio

Per il principio dell'esperimento 03 cosa chiamiamo output è arbitrario: l'anello passa per
lo stato completo, noi leggiamo solo R (oppure solo VOCE). R e VOCE rientrano nell'anello
con peso zero.

Regola della mano destra, per ogni (cella p, direzione d) non di uscita:
    prova nell'ordine  destra(d), dritto d, sinistra(d), indietro(d);
    la prima libera è la mossa. Ogni scelta k è un neurone nascosto che fa l'AND di:
    P[p], D[d], cella k libera, celle delle scelte precedenti murate.
"""
import argparse

import numpy as np

N_SIDE = 8
DIRS = [(-1, 0), (0, 1), (1, 0), (0, -1)]  # N, E, S, O
DIR_NAMES = ["N", "E", "S", "O"]
ARROWS = ["↑", "→", "↓", "←"]
ENTRY, EXIT = (0, 0), (7, 7)

# layout dello stato
iM, iP, iD, iR = 0, 64, 128, 132
iSTOP, iVOCE = 136, 137
N_STATE = 138


def cell(r, c):
    return r * N_SIDE + c


def neighbor(p, d):
    r, c = divmod(p, N_SIDE)
    r2, c2 = r + DIRS[d][0], c + DIRS[d][1]
    if 0 <= r2 < N_SIDE and 0 <= c2 < N_SIDE:
        return cell(r2, c2)
    return None  # fuori dal labirinto = muro


def step(z):
    return (z > 0).astype(float)


# ---------------------------------------------------------------- costruzione dei pesi
def build_network():
    rows1, b1 = [], []          # righe di W1 (una per neurone nascosto)
    targets = []                # per ogni nascosto: lista di (indice stato', peso)

    def hidden(weights, bias, outs):
        w = np.zeros(N_STATE)
        for i, v in weights:
            w[i] += v
        rows1.append(w)
        b1.append(bias)
        targets.append(outs)

    exit_p = cell(*EXIT)

    # copia del labirinto: M'[i] = M[i]
    for i in range(64):
        hidden([(iM + i, 1.0)], -0.5, [(iM + i, 1.0)])

    # mosse: AND(P[p], D[d], libera(k), murate(scelte precedenti))
    for p in range(64):
        if p == exit_p:
            continue
        for d in range(4):
            order = [(d + 1) % 4, d, (d + 3) % 4, (d + 2) % 4]  # destra, dritto, sinistra, indietro
            for j, dk in enumerate(order):
                q = neighbor(p, dk)
                if q is None:
                    continue  # mossa impossibile
                w = [(iP + p, 1.0), (iD + d, 1.0), (iM + q, -1.0)]  # libera = M[q] spento
                n_lit = 3
                for de in order[:j]:  # le scelte precedenti devono essere murate
                    qe = neighbor(p, de)
                    if qe is None:
                        continue  # bordo: già murata, letterale sempre vero
                    w.append((iM + qe, 1.0))
                    n_lit += 1
                # AND: somma dei letterali veri = n_lit; il letterale "M[q] spento" vale 1 - M[q]
                bias = 1.0 - (n_lit - 0.5)
                hidden(w, bias, [(iP + q, 1.0), (iD + dk, 1.0), (iR + dk, 1.0),
                                 (iVOCE, float(dk + 1))])

    # all'uscita: resta fermo, accende STOP, R spenti, VOCE = 0 (silenzio)
    hidden([(iP + exit_p, 1.0)], -0.5, [(iP + exit_p, 1.0), (iSTOP, 1.0)])
    for d in range(4):
        hidden([(iP + exit_p, 1.0), (iD + d, 1.0)], -1.5, [(iD + d, 1.0)])

    W1 = np.array(rows1)
    b1 = np.array(b1)
    K = len(rows1)
    W2 = np.zeros((N_STATE, K))
    for k, outs in enumerate(targets):
        for i, v in outs:
            W2[i, k] = v
    b2 = np.full(N_STATE, -0.5)
    b2[iVOCE] = 0.0
    return W1, b1, W2, b2


def loop_step(net, s):
    W1, b1, W2, b2 = net
    h = step(W1 @ s + b1)
    z = W2 @ h + b2
    s2 = step(z)
    s2[iVOCE] = z[iVOCE]  # narratore lineare
    return s2


def initial_state(maze):
    s = np.zeros(N_STATE)
    s[iM:iM + 64] = maze.ravel()
    s[iP + cell(*ENTRY)] = 1.0
    s[iD + 1] = 1.0  # guarda a Est
    return s


def run_network(net, maze, T_max=300):
    s = initial_state(maze)
    seq, voce, positions = [], [], [ENTRY]
    for _ in range(T_max):
        s = loop_step(net, s)
        if s[iSTOP] > 0.5:  # troncamento
            break
        r = np.flatnonzero(s[iR:iR + 4] > 0.5)
        seq.append(int(r[0]) if len(r) == 1 else -1)
        voce.append(s[iVOCE])
        positions.append(divmod(int(np.flatnonzero(s[iP:iP + 64])[0]), N_SIDE))
    return seq, voce, positions, s


# ---------------------------------------------------------------- labirinti e riferimento
def random_maze(rng):
    """Albero di pixel aperti cresciuto da ENTRY: niente anelli. 1 = muro (nero)."""
    while True:
        m = np.ones((N_SIDE, N_SIDE))
        m[ENTRY] = 0
        while True:
            cand = []
            for r in range(N_SIDE):
                for c in range(N_SIDE):
                    if m[r, c] == 0:
                        continue
                    nb = [(r + a, c + b) for a, b in DIRS
                          if 0 <= r + a < N_SIDE and 0 <= c + b < N_SIDE]
                    if sum(m[x] == 0 for x in nb) == 1:
                        cand.append((r, c))
            if not cand:
                break
            m[cand[rng.integers(len(cand))]] = 0
        if m[EXIT] == 0:
            return m


def reference_solver(maze, T_max=300):
    p, d, seq = cell(*ENTRY), 1, []
    free = lambda q: q is not None and maze.ravel()[q] == 0
    while p != cell(*EXIT) and len(seq) < T_max:
        for dk in [(d + 1) % 4, d, (d + 3) % 4, (d + 2) % 4]:
            q = neighbor(p, dk)
            if free(q):
                p, d = q, dk
                seq.append(dk)
                break
    return seq


def shortest_len(maze):
    from collections import deque
    dist = {ENTRY: 0}
    dq = deque([ENTRY])
    while dq:
        r, c = dq.popleft()
        for a, b in DIRS:
            x = (r + a, c + b)
            if 0 <= x[0] < N_SIDE and 0 <= x[1] < N_SIDE and maze[x] == 0 and x not in dist:
                dist[x] = dist[(r, c)] + 1
                dq.append(x)
    return dist[EXIT]


def render(maze, pos, trail):
    out = []
    for r in range(N_SIDE):
        row = ""
        for c in range(N_SIDE):
            if (r, c) == pos:
                row += "@"
            elif (r, c) == EXIT:
                row += "U"
            elif maze[r, c] == 1:
                row += "█"
            elif (r, c) in trail:
                row += "·"
            else:
                row += " "
        out.append(row)
    return out


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--trials", type=int, default=500)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--show", action="store_true", help="mostra il racconto passo per passo")
    a = ap.parse_args()
    rng = np.random.default_rng(a.seed)

    net = build_network()
    W1, _, W2, _ = net
    print(f"rete chiusa {N_STATE}-{W1.shape[0]}-{N_STATE}, pesi non nulli: "
          f"{np.count_nonzero(W1) + np.count_nonzero(W2)}")

    # un esempio raccontato
    maze = random_maze(rng)
    seq, voce, pos, _ = run_network(net, maze)
    print("\nlabirinto (input istantaneo):")
    print("\n".join("  " + r for r in render(maze, ENTRY, set())))
    print(f"\nracconto della rete ({len(seq)} passi, poi STOP):")
    print("  " + "".join(ARROWS[d] for d in seq))
    print("  neurone narratore:", " ".join(f"{v:.0f}" for v in voce), "| 0 (silenzio)")
    if a.show:
        for t in range(len(seq)):
            print(f"\nt={t + 1}  {DIR_NAMES[seq[t]]}")
            print("\n".join("  " + r for r in render(maze, pos[t + 1], set(pos[:t + 1]))))
    print("\npercorso:")
    print("\n".join("  " + r for r in render(maze, EXIT, set(pos))))

    # verifica su molti labirinti
    ok = 0
    ratios = []
    for _ in range(a.trials):
        m = random_maze(rng)
        seq, _, pos, s = run_network(net, m)
        ref = reference_solver(m)
        good = seq == ref and pos[-1] == EXIT and s[iSTOP] > 0.5
        ok += good
        ratios.append(len(seq) / shortest_len(m))
    print(f"\n{a.trials} labirinti casuali: racconto della rete identico al risolutore classico "
          f"e uscita raggiunta in {ok}/{a.trials}")
    print(f"lunghezza del racconto / percorso più corto: mediana {np.median(ratios):.2f}, "
          f"max {np.max(ratios):.2f}")


if __name__ == "__main__":
    main()
