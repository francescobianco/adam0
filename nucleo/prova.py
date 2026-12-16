"""Prova del nucleo: il processo C fa davvero quello che dicono le regole?

1. Esegue ./adam0 con un copione, in tempo simulato. A ogni giro la traccia dà i neuroni del
   nucleo prima del passo (S, dopo la scrittura del mondo) e dopo (T).
2. Per ogni giro ricalcola T da S con le regole del nucleo scritte in chiaro (if/else, non
   pesi) e confronta.
3. Controlla i comportamenti: abituazione, concentrazione con la porta chiusa, senso che
   riapre l'attenzione, iniziativa, battito a 1 Hz reale con qualunque clock.
4. Controlla la conversazione: cosa risponde l'automa che parla a ogni messaggio.
5. Il corpo: risposte e reazioni spontanee al carico della macchina.
6. Sonno e risveglio con la memoria.
"""
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

import genera_pesi as G

QUI = Path(__file__).parent
BIN = QUI / "adam0"

EVENTI = """
20 /evento 0.6
100 /evento 0.3
104 /evento 0.3
108 /evento 0.3
400 /evento 1.0
420 /evento 0.2
700 /senso 0.8
705 /evento 0.9
720 /evento 0.4
900 /senso 0
"""

DIALOGO = """
20 ciao
80 Come stai?
160 banana
240 banana
320 chi sei
400 grazie
440 zitto
450 ciao
700 /evento 0.6
800 mela pera
"""
CORPO = """
20 /corpo 0.5 0.4 0
30 macchina
120 /corpo 0.1 0.4
130 come va la macchina
220 /corpo 0.95 0.4
300 macchina
400 /corpo 0.2 0.95
500 /corpo 0.2 0.5
600 /corpo 0.2 0.95
"""
ATTESE_CORPO = [
    "la macchina lavora.",
    "la macchina riposa.",
    "sto faticando.",
    "la macchina corre, la sento calda.",
    "la memoria scarseggia.",
    "la memoria scarseggia.",
]

ATTESE = [
    "ciao! sono adam0.",
    "tranquillo, un po' annoiato.",
    "non capisco: banana?",
    "me l'hai detto prima.",
    "una rete chiusa che gira per sempre.",
    "prego.",
    "mi concentro, aspetta.",
    "eccomi.",
    "ciao! sono adam0.",
    "cosa succede?",
    "non capisco: pera?",
    "mi annoio.",
]


def esegui(dt, giri, copione, stato, rinasci=True):
    cmd = [str(BIN), "--dt-simulato", str(dt), "--giri", str(giri), "--traccia", "--semplice",
           "--pesi", str(QUI / "pesi" / "adam0.pesi"), "--stato", str(stato)]
    if copione:
        cmd += ["--copione", str(copione)]
    if rinasci:
        cmd.append("--rinasci")
    out = subprocess.run(cmd, stdin=subprocess.DEVNULL, capture_output=True, text=True, check=True).stdout
    righe = out.splitlines()
    nomi = next(r for r in righe if r.startswith("# nomi")).split()[2:]
    leggi = lambda t: np.array([[float(x) for x in r.split()[1:]] for r in righe if r.startswith(t + " ")])
    racconto = [r[2:] for r in righe if r.startswith("# ")]
    return nomi, leggi("S"), leggi("T"), racconto


def regole(v):
    """Il nucleo scritto come regole, senza pesi. v: dizionario nome -> valore (prima del passo)."""
    dt, S, F, EV, FT, Z = v["DT"], v["SENSO"], v["F"], v["EVENTO"], v["FT"], v["ZITTO"]
    phi, A, Q, N, In = v["FASE"], v["ABITUAZIONE"], v["QUIETE"], v["NOVITA"], v["INTENZIONE"]
    n = {}
    z = phi + G.F_HZ * dt
    n["FASE"] = z - (z > 1) - (z > 2)
    n["ABITUAZIONE"] = min(max(A + G.A_SU * F - G.A_GIU * dt, 0), 1)
    n["NOVITA"] = float(F - A / G.SOGLIA_NUOVO > 0)
    iniz = (Q - G.Q_NOIA - G.K_NOIA * In - G.M * (N + F + FT + Z)) > 0
    q = 0.0 if (F > 0 or FT > 0) else min(Q + dt, G.Q_MAX)
    n["QUIETE"] = q - G.Q_NOIA * iniz
    if Z > 0.5:
        n["INTENZIONE"] = 1.0
    else:
        n["INTENZIONE"] = (EV if N > 0.5 else max(In - G.I_GIU * dt, 0)) + G.I_INIZIATIVA * iniz
    n["ATTENZIONE"] = 0.0 if In - G.SOGLIA_CONC - G.K_SENSO * S > 0 else 1.0
    n["AZIONE"] = max(In - G.K_AZIONE * phi, 0)
    griglia = np.arange(G.NODI_BATTITO + 1) / G.NODI_BATTITO
    n["BATTITO"] = np.interp(phi, griglia, np.sin(2 * np.pi * griglia))
    n["UMORE"] = 0.7 * In + 0.3 * S
    n["SENSO"], n["EVENTO"], n["F"], n["FT"], n["DT"] = S, EV, 0.0, 0.0, 0.0
    return n


def errore_regole(nomi, S, T):
    col = {k: i + 2 for i, k in enumerate(nomi)}
    peggio = 0.0
    for s, t in zip(S, T):
        atteso = regole({k: s[c] for k, c in col.items()})
        peggio = max(peggio, max(abs(t[col[k]] - v) for k, v in atteso.items()))
    return peggio


def frasi(racconto):
    return [r.split("adam0> ", 1)[1] for r in racconto if "adam0> " in r]


def main():
    subprocess.run(["make", "-s", "-C", str(QUI), "adam0"], check=True)
    ok = True

    def verifica(cond, testo):
        nonlocal ok
        ok &= bool(cond)
        print(f"  {'✓' if cond else '✗'} {testo}")

    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        dt = 0.05

        cop = tmp / "eventi.txt"
        cop.write_text(EVENTI)
        nomi, S, T, racconto = esegui(dt, 2400, cop, tmp / "a.stato")
        print(f"1. processo C contro regole in chiaro: {len(T)} giri con eventi e senso")
        e1 = errore_regole(nomi, S, T)
        verifica(e1 < 1e-9, f"il nucleo segue le regole a ogni giro (errore massimo {e1:.1e})")

        print("2. comportamenti")
        txt = "\n".join(racconto)
        eventi = [r for r in racconto if r.split("] ")[-1].startswith("evento ")]
        verifica([("nuovo" in r) for r in eventi[:4]] == [True, True, False, False],
                 "abituazione: due eventi ravvicinati sono nuovi, il terzo e il quarto no")
        verifica("aspetta, l'attenzione è chiusa" in txt and "fine: concentrazione" in txt,
                 "concentrazione: con INTENZIONE 1 la porta si chiude e l'evento aspetta")
        col = lambda k: T[:, 2 + nomi.index(k)]
        t = T[:, 1]
        da = (t > 35.3) & (t < 36)
        verifica((col("INTENZIONE")[da] > G.SOGLIA_CONC).all() and (col("ATTENZIONE")[da] == 1).all(),
                 "un SENSO forte tiene aperta l'attenzione anche con INTENZIONE 0,9")
        n_iniz = sum(r.endswith("iniziativa") for r in racconto)
        verifica(n_iniz >= 3, f"iniziativa: senza eventi il nucleo si dà un compito da solo ({n_iniz} volte)")

        print("3. battito a 1 Hz reale con qualunque clock (BATTITO = sin 2π·t, un giro di ritardo)")
        for hz in [5, 20, 100]:
            nb, _, Tb, _ = esegui(1 / hz, 30 * hz, None, tmp / "b.stato")
            tb, b = Tb[:, 1], Tb[:, 2 + nb.index("BATTITO")]
            e = np.abs(b - np.sin(2 * np.pi * (tb - 1 / hz))).max()
            verifica(e < 3e-3, f"{hz:3d} giri/s: errore massimo {e:.1e}")

        print("4. conversazione: l'automa che parla")
        cop = tmp / "dialogo.txt"
        cop.write_text(DIALOGO)
        nomi, S, T, racconto = esegui(dt, 1500, cop, tmp / "d.stato")
        dette = frasi(racconto)
        for i, attesa in enumerate(ATTESE):
            detta = dette[i] if i < len(dette) else "(niente)"
            verifica(detta == attesa, f"«{attesa}»" + ("" if detta == attesa else f" — detto invece: «{detta}»"))
        e4 = errore_regole(nomi, S, T)
        verifica(e4 < 1e-9, f"anche mentre ascolta e parla il nucleo segue le regole (errore {e4:.1e})")
        for hz in [8, 50]:
            _, _, _, r2 = esegui(1 / hz, int(30 * hz), _scala(DIALOGO, hz * dt, tmp / f"d{hz}.txt"), tmp / "e.stato")
            d2 = frasi(r2)[:6]
            verifica(d2 == ATTESE[:6], f"a {hz} giri/s dice le stesse frasi")

        print("5. il corpo: CPU, RAM e GPU come ingressi continui (valori imposti con /corpo)")
        cop = tmp / "corpo.txt"
        cop.write_text(CORPO)
        nomi, S, T, racconto = esegui(dt, 650, cop, tmp / "k.stato")
        dette = [f for f in frasi(racconto) if f != "mi annoio."]
        for i, attesa in enumerate(ATTESE_CORPO):
            detta = dette[i] if i < len(dette) else "(niente)"
            verifica(detta == attesa, f"«{attesa}»" + ("" if detta == attesa else f" — detto invece: «{detta}»"))
        verifica(sum("fine: memoria stretta" in r for r in racconto) == 1,
                 "isteresi: la memoria stretta si spegne quando la RAM scende sotto 0,85 e si riaccende sopra 0,9")
        e5 = errore_regole(nomi, S, T)
        verifica(e5 < 1e-9, f"il nucleo segue le regole anche con il corpo (errore {e5:.1e})")

        print("6. sonno e risveglio")
        st = tmp / "c.stato"
        cop = tmp / "dialogo.txt"
        nomi, _, T1, _ = esegui(dt, 500, cop, st)
        _, S2, T2, r2 = esegui(dt, 1, None, st, rinasci=False)
        verifica(any("si risveglia" in r for r in r2), "al riavvio ritrova la memoria salvata")
        primo = {k: T1[-1, 2 + i] for i, k in enumerate(nomi)}
        primo.update(DT=dt, SENSO=0.0)
        verifica(np.abs(S2[0, 2:] - np.array([primo[k] for k in nomi])).max() < 1e-12,
                 "il primo giro dopo il risveglio riparte esattamente da dove era rimasto")

    print("\nTUTTO VERIFICATO" if ok else "\nQUALCOSA NON TORNA")
    sys.exit(0 if ok else 1)


def _scala(copione, fattore, p):
    """Lo stesso copione a un'altra velocità del clock: i giri si moltiplicano, i secondi no."""
    righe = []
    for r in copione.strip().splitlines():
        g, resto = r.split(" ", 1)
        righe.append(f"{max(1, round(int(g) * fattore))} {resto}")
    p.write_text("\n".join(righe) + "\n")
    return p


if __name__ == "__main__":
    main()
