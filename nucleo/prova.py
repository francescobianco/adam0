"""Prova del nucleo: il processo C fa davvero quello che dicono le regole?

1. Esegue ./adam0 con un copione, in tempo simulato, e legge lo stato a ogni giro.
2. Rifà la stessa vita con un riferimento Python scritto con le regole in chiaro
   (if/else, non pesi) e confronta i due stati giro per giro.
3. Controlla i comportamenti promessi in ADAM0.md: abituazione, concentrazione con la porta
   chiusa, senso che riapre l'attenzione, iniziativa, battito a 1 Hz reale con qualunque clock,
   sonno e risveglio con la memoria.
"""
import math
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

import genera_pesi as G

QUI = Path(__file__).parent
BIN = QUI / "adam0"
I = G.IDX
COPIONE = """
20 evento 0.6
100 evento 0.3
104 evento 0.3
108 evento 0.3
400 evento 1.0
420 evento 0.2
700 senso 0.8
705 evento 0.9
720 evento 0.4
900 senso 0
"""


def esegui(dt, giri, copione, stato, rinasci=True):
    cmd = [str(BIN), "--dt-simulato", str(dt), "--giri", str(giri), "--traccia",
           "--pesi", str(QUI / "pesi" / "adam0.pesi"), "--stato", str(stato)]
    if copione:
        cmd += ["--copione", str(copione)]
    if rinasci:
        cmd.append("--rinasci")
    out = subprocess.run(cmd, stdin=subprocess.DEVNULL, capture_output=True, text=True, check=True).stdout
    T = np.array([[float(x) for x in r.split()[1:]] for r in out.splitlines() if r.startswith("T ")])
    racconto = [r[2:] for r in out.splitlines() if r.startswith("# ")]
    return T, racconto


def regole(s):
    """Il nucleo scritto come regole, senza pesi."""
    g = lambda k: s[I[k]]
    dt, S, F, EV = g("DT"), g("SENSO"), g("F"), g("EVENTO")
    phi, A, Q, N, In = g("FASE"), g("ABITUAZIONE"), g("QUIETE"), g("NOVITA"), g("INTENZIONE")
    n = np.zeros_like(s)
    z = phi + G.F_HZ * dt
    n[I["FASE"]] = z - (z > 1) - (z > 2)
    n[I["ABITUAZIONE"]] = min(max(A + G.A_SU * F - G.A_GIU * dt, 0), 1)
    nuovo = F - A / G.SOGLIA_NUOVO > 0
    n[I["NOVITA"]] = float(nuovo)
    iniz = (Q - G.Q_NOIA - G.K_NOIA * In - G.M * N - G.M * F) > 0
    q = 0.0 if F > 0 else min(Q + dt, G.Q_MAX)
    n[I["QUIETE"]] = q - G.Q_NOIA * iniz
    n[I["INTENZIONE"]] = (EV if N > 0.5 else max(In - G.I_GIU * dt, 0)) + G.I_INIZIATIVA * iniz
    n[I["ATTENZIONE"]] = 0.0 if In - G.SOGLIA_CONC - G.K_SENSO * S > 0 else 1.0
    n[I["AZIONE"]] = max(In - G.K_AZIONE * phi, 0)
    griglia = np.arange(G.NODI_BATTITO + 1) / G.NODI_BATTITO
    n[I["BATTITO"]] = np.interp(phi, griglia, np.sin(2 * np.pi * griglia))
    n[I["UMORE"]] = 0.7 * In + 0.3 * S
    n[I["SENSO"]], n[I["EVENTO"]] = S, EV
    return n


def riferimento(dt, giri, copione_testo):
    battute = {}
    for r in copione_testo.strip().splitlines():
        g, *resto = r.split()
        battute.setdefault(int(g), []).append(resto)
    s = G.costruisci()[5].copy()
    senso, attesa, T = 0.0, None, []
    for giro in range(1, giri + 1):
        for cmd, *arg in battute.get(giro, []):
            if cmd == "evento":
                attesa = float(arg[0]) if arg else 1.0
            elif cmd == "senso":
                senso = float(arg[0])
        s[I["DT"]], s[I["SENSO"]] = dt, senso
        if attesa is not None and s[I["ATTENZIONE"]] >= 0.5:
            s[I["F"]], s[I["EVENTO"]], attesa = 1.0, attesa, None
        s = regole(s)
        T.append(s.copy())
    return np.array(T)


def main():
    subprocess.run(["make", "-s", "-C", str(QUI), "adam0"], check=True)
    ok = True

    def verifica(cond, testo):
        nonlocal ok
        ok &= bool(cond)
        print(f"  {'✓' if cond else '✗'} {testo}")

    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        cop = tmp / "copione.txt"
        cop.write_text(COPIONE)
        dt, giri = 0.05, 2400
        T, racconto = esegui(dt, giri, cop, tmp / "a.stato")
        R = riferimento(dt, giri, COPIONE)
        err = np.abs(T[:, 2:] - R).max()
        print(f"1. processo C contro regole in chiaro: {giri} giri, errore massimo {err:.1e}")
        verifica(err < 1e-9, "lo stato del processo coincide con le regole a ogni giro")

        print("2. comportamenti")
        txt = "\n".join(racconto)
        eventi = [r for r in racconto if "▸ evento" in r]
        verifica([("nuovo" in r) for r in eventi[:4]] == [True, True, False, False],
                 "abituazione: due eventi ravvicinati sono nuovi, il terzo e il quarto no")
        verifica("aspetta, l'attenzione è chiusa" in txt and "fine: concentrazione" in txt,
                 "concentrazione: con INTENZIONE 1 la porta si chiude e l'evento aspetta")
        col = lambda k: T[:, 2 + I[k]]
        t = T[:, 1]
        da = (t > 35.3) & (t < 36)
        verifica((col("INTENZIONE")[da] > G.SOGLIA_CONC).all() and (col("ATTENZIONE")[da] == 1).all(),
                 "un SENSO forte tiene aperta l'attenzione anche con INTENZIONE 0,9")
        n_iniz = sum("iniziativa" in r for r in racconto)
        verifica(n_iniz >= 3, f"iniziativa: senza eventi il nucleo si dà un compito da solo ({n_iniz} volte)")

        print("3. battito a 1 Hz reale con qualunque clock (BATTITO = sin 2π·t, un giro di ritardo)")
        for hz in [5, 20, 100]:
            Tb, _ = esegui(1 / hz, 30 * hz, None, tmp / "b.stato")
            tb, b = Tb[:, 1], Tb[:, 2 + I["BATTITO"]]
            atteso = np.sin(2 * np.pi * (tb - 1 / hz))
            e = np.abs(b - atteso).max()
            verifica(e < 3e-3, f"{hz:3d} giri/s: errore massimo {e:.1e}")

        print("4. sonno e risveglio")
        st = tmp / "c.stato"
        T1, _ = esegui(dt, 500, cop, st)
        T2, r2 = esegui(dt, 1, None, st, rinasci=False)
        primo = regole(_scrivi(T1[-1, 2:], dt))
        verifica(any("si risveglia" in r for r in r2), "al riavvio ritrova la memoria salvata")
        verifica(np.abs(T2[0, 2:] - primo).max() < 1e-9, "il primo giro dopo il risveglio continua da dove era rimasto")

    print("\nTUTTO VERIFICATO" if ok else "\nQUALCOSA NON TORNA")
    sys.exit(0 if ok else 1)


def _scrivi(s, dt):
    s = s.copy()
    s[I["DT"]], s[I["SENSO"]] = dt, 0.0
    return s


if __name__ == "__main__":
    main()
