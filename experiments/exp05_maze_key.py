"""
Adam0 - Esperimento 05: labirinto con chiave, input successivi e percentuali di memoria.

Come l'esperimento 04 (regola della mano destra, pesi costruiti, nessun addestramento), ma
l'uscita si apre solo se la rete ha raccolto la chiave. Senza chiave la cella d'uscita è
una cella qualsiasi e la rete ci passa sopra senza fermarsi.

Due input in successione (ogni input SOVRASCRIVE i neuroni su cui viene scritto):
    input 1: labirinto A con la chiave   -> la rete la raccoglie, esce, STOP
    input 2: labirinto B senza chiave    -> esce solo se ricorda di avere la chiave

Stato dell'anello (strato di taglio, n = 203):
    M[64]  labirinto          K[64]  posizione della chiave nella foto
    P[64]  posizione          D[4]   direzione in cui guarda
    R[4]   passo fatto        STOP   fine del racconto
    CHIAVE chiave in tasca    VOCE   narratore lineare (1..4 = N,E,S,O, 0 = silenzio)

Configurazioni (Teoria delle Configurazioni d'Anello) per l'input 2:
    C0 reset         : si sovrascrive tutto                 -> memoria 0%
    C1 ricorda chiave: tutto tranne CHIAVE                  -> memoria 1/203 = 0.5%
    C2 ricorda troppo: solo la foto (M, K)                  -> memoria 75/203 = 37%
"""
import argparse

import numpy as np

from exp04_maze import ARROWS, DIRS, ENTRY, EXIT, N_SIDE, cell, neighbor, random_maze, step

iM, iK, iP, iD, iR = 0, 64, 128, 192, 196
iSTOP, iCHIAVE, iVOCE = 200, 201, 202
N_STATE = 203
EXIT_P = cell(*EXIT)

REGIONS = {
    "M": range(iM, iM + 64), "K": range(iK, iK + 64), "P": range(iP, iP + 64),
    "D": range(iD, iD + 4), "R": range(iR, iR + 4),
    "STOP": [iSTOP], "CHIAVE": [iCHIAVE], "VOCE": [iVOCE],
}
CONFIGS = {
    "C0 reset completo": ["M", "K", "P", "D", "R", "STOP", "CHIAVE", "VOCE"],
    "C1 ricorda la chiave": ["M", "K", "P", "D", "R", "STOP", "VOCE"],
    "C2 ricorda troppo": ["M", "K"],
}


# ---------------------------------------------------------------- costruzione dei pesi
def build_network():
    rows1, b1, targets = [], [], []

    def hidden(lits, outs):
        """AND di letterali: lits = [(indice, +1 acceso | -1 spento)]."""
        w = np.zeros(N_STATE)
        n_pos = 0
        for i, sgn in lits:
            w[i] += sgn
            n_pos += sgn > 0
        rows1.append(w)
        b1.append(-(n_pos - 0.5))
        targets.append(outs)

    # la foto rientra identica: labirinto e chiave
    for i in range(128):
        hidden([(i, +1)], [(i, 1.0)])

    # memoria della chiave: CHIAVE' = CHIAVE OR (P[p] AND K[p])
    hidden([(iCHIAVE, +1)], [(iCHIAVE, 1.0)])
    for p in range(64):
        hidden([(iP + p, +1), (iK + p, +1)], [(iCHIAVE, 1.0)])

    # mosse della mano destra; sulla cella d'uscita solo se la chiave NON c'è
    for p in range(64):
        for d in range(4):
            order = [(d + 1) % 4, d, (d + 3) % 4, (d + 2) % 4]
            for j, dk in enumerate(order):
                q = neighbor(p, dk)
                if q is None:
                    continue
                lits = [(iP + p, +1), (iD + d, +1), (iM + q, -1)]
                lits += [(iM + neighbor(p, de), +1) for de in order[:j]
                         if neighbor(p, de) is not None]
                if p == EXIT_P:
                    lits.append((iCHIAVE, -1))
                hidden(lits, [(iP + q, 1.0), (iD + dk, 1.0), (iR + dk, 1.0),
                              (iVOCE, float(dk + 1))])

    # all'uscita CON la chiave: fermo, STOP, silenzio
    hidden([(iP + EXIT_P, +1), (iCHIAVE, +1)], [(iP + EXIT_P, 1.0), (iSTOP, 1.0)])
    for d in range(4):
        hidden([(iP + EXIT_P, +1), (iCHIAVE, +1), (iD + d, +1)], [(iD + d, 1.0)])

    W1, b1 = np.array(rows1), np.array(b1)
    W2 = np.zeros((N_STATE, len(rows1)))
    for k, outs in enumerate(targets):
        for i, v in outs:
            W2[i, k] += v
    b2 = np.full(N_STATE, -0.5)
    b2[iVOCE] = 0.0
    return W1, b1, W2, b2


def loop_step(net, s):
    W1, b1, W2, b2 = net
    z = W2 @ step(W1 @ s + b1) + b2
    s2 = step(z)
    s2[iVOCE] = z[iVOCE]
    return s2


# ---------------------------------------------------------------- input e racconto
def photo(maze, key):
    """Valori che l'input scrive: la foto e lo stato di partenza standard."""
    v = np.zeros(N_STATE)
    v[iM:iM + 64] = maze.ravel()
    if key is not None:
        v[iK + cell(*key)] = 1.0
    v[iP + cell(*ENTRY)] = 1.0
    v[iD + 1] = 1.0  # guarda a Est
    return v


def write_input(s, v, regions):
    """Sovrascrive solo i neuroni delle regioni scelte."""
    s = s.copy()
    for r in regions:
        idx = list(REGIONS[r])
        s[idx] = v[idx]
    return s


def tell(net, s, T_max=300):
    seq, pos = [], []
    for _ in range(T_max):
        s = loop_step(net, s)
        if s[iSTOP] > 0.5:
            return seq, pos, s, True
        seq.append(int(np.argmax(s[iR:iR + 4])))
        pos.append(divmod(int(np.argmax(s[iP:iP + 64])), N_SIDE))
    return seq, pos, s, False  # troncato a forza: non è uscita


def reference(maze, key, has_key, T_max=300):
    """Risolutore classico con la stessa regola, per la verifica."""
    p, d, seq = cell(*ENTRY), 1, []
    free = lambda q: q is not None and maze.ravel()[q] == 0
    while len(seq) < T_max:
        if key is not None and p == cell(*key):
            has_key = True
        if p == EXIT_P and has_key:
            return seq, True
        for dk in [(d + 1) % 4, d, (d + 3) % 4, (d + 2) % 4]:
            q = neighbor(p, dk)
            if free(q):
                p, d = q, dk
                seq.append(dk)
                break
    return seq, False


def random_key(maze, rng):
    opts = [(r, c) for r in range(N_SIDE) for c in range(N_SIDE)
            if maze[r, c] == 0 and (r, c) not in (ENTRY, EXIT)]
    return opts[rng.integers(len(opts))]


def render(maze, key, trail, here):
    rows = []
    for r in range(N_SIDE):
        row = ""
        for c in range(N_SIDE):
            x = (r, c)
            row += ("@" if x == here else "U" if x == EXIT else "k" if x == key else
                    "█" if maze[x] == 1 else "·" if x in trail else " ")
        rows.append("  " + row)
    return "\n".join(rows)


def memory_pct(regions):
    written = sum(len(REGIONS[r]) for r in regions)
    return 100.0 * (N_STATE - written) / N_STATE


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--trials", type=int, default=500)
    ap.add_argument("--seed", type=int, default=2)
    a = ap.parse_args()
    rng = np.random.default_rng(a.seed)
    net = build_network()
    print(f"rete chiusa {N_STATE}-{net[0].shape[0]}-{N_STATE}\n")

    # ---- un esempio raccontato
    A = random_maze(rng); kA = random_key(A, rng)
    B = random_maze(rng)
    s = write_input(np.zeros(N_STATE), photo(A, kA), REGIONS.keys())
    seq, pos, s_end, out = tell(net, s)
    print("INPUT 1: labirinto A con la chiave (k)")
    print(render(A, kA, set(pos), EXIT if out else pos[-1]))
    print(f"  racconto ({len(seq)} passi): {''.join(ARROWS[d] for d in seq)}")
    print(f"  uscito: {out}\n")

    print("INPUT 2: labirinto B, senza chiave")
    for name, regions in CONFIGS.items():
        s2 = write_input(s_end, photo(B, None), regions)
        seq2, pos2, _, out2 = tell(net, s2)
        story = "".join(ARROWS[d] for d in seq2)
        story = story if len(story) <= 60 else story[:60] + "…"
        print(f"\n  {name}  (memoria {memory_pct(regions):.1f}%)")
        if out2 and not seq2:
            esito = "STOP immediato senza muoversi: crede di essere ancora all'uscita di A"
        elif out2:
            esito = f"esce dal labirinto B in {len(seq2)} passi"
        else:
            esito = f"non esce: troncato a forza dopo {len(seq2)} passi"
        print(f"    {esito}")
        print(f"    racconto: {story if story else '(nessun passo: silenzio)'}")

    # ---- verifica su molte coppie di labirinti
    print(f"\n== {a.trials} coppie di labirinti casuali ==")
    stats = {n: [0, 0] for n in CONFIGS}
    ok_ep1 = 0
    for _ in range(a.trials):
        A = random_maze(rng); kA = random_key(A, rng); B = random_maze(rng)
        s = write_input(np.zeros(N_STATE), photo(A, kA), REGIONS.keys())
        seq, _, s_end, out = tell(net, s)
        ok_ep1 += out and seq == reference(A, kA, False)[0]
        for name, regions in CONFIGS.items():
            seq2, _, _, out2 = tell(net, write_input(s_end, photo(B, None), regions))
            stats[name][0] += out2 and len(seq2) > 0  # uscita vera: B va percorso
            if name.startswith("C0"):
                stats[name][1] += seq2 == reference(B, None, False)[0]
            elif name.startswith("C1"):
                stats[name][1] += seq2 == reference(B, None, True)[0]
            else:
                stats[name][1] += seq2 == []  # resta fermo: ricorda di aver già finito
    print(f"input 1: uscita con la chiave e racconto identico al risolutore: {ok_ep1}/{a.trials}")
    for name, (outs, match) in stats.items():
        print(f"input 2, {name:22s}: escono davvero da B {outs:4d}/{a.trials}, "
              f"comportamento atteso {match}/{a.trials}")


if __name__ == "__main__":
    main()
