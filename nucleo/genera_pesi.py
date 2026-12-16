"""Genera i pesi del nucleo cognitivo Adam0 (nucleo/pesi/adam0.pesi).

Il nucleo è UNA rete chiusa ad anello: strato di taglio di 13 neuroni, uno strato nascosto
di 81 neuroni (ReLU o soglia), di nuovo 13 neuroni. I pesi non sono addestrati: ogni neurone
nascosto è una regola leggibile, scritta qui per ragionamento.

Gli organi descritti in ADAM0.md, tutti presenti anche se piccoli:

  ingressi continui    DT (tempo reale dall'ultimo giro), SENSO (valore del mondo)
  ingressi a richiesta F (è arrivato un evento), EVENTO (intensità del comando)
  memoria latente      FASE (ritmo interno, 1 Hz reale), ABITUAZIONE, QUIETE (secondi senza
                       eventi), NOVITA (l'ultimo evento era nuovo)
  memoria visibile     INTENZIONE (il compito in corso)
  uscite continue      ATTENZIONE (maschera: 1 = la porta degli eventi è aperta),
                       AZIONE (impulso a ogni battito, forte quanto l'intenzione),
                       BATTITO (sin 2π·FASE: il ritmo, indipendente dal clock), UMORE

Regole (s = stato dopo la scrittura del mondo, s' = stato al giro dopo):

  FASE'        = (FASE + F_HZ·DT) mod 1                       ritmo nel tempo reale (exp07)
  ABITUAZIONE' = clip(A + 0.4·F − 0.05·DT, 0, 1)              ogni evento abitua, il tempo fa
                                                              dimenticare (exp06)
  NOVITA'      = [F − 2·A > 0]                                evento nuovo se A < 0,5
  INTENZIONE'  = EVENTO                   se NOVITA            adotta il comando nuovo
               = max(I − 0.05·DT, 0)      altrimenti          il compito svanisce in 20 s
               + 0.5·INIZIATIVA                               si dà un compito da solo
  INIZIATIVA   = [QUIETE − 15 − 100·I > 0] e nessun evento     noia: più è libero, prima parte
  QUIETE'      = min(QUIETE + DT, 60) se F = 0, altrimenti 0, − 15 se c'è iniziativa
  ATTENZIONE'  = 1 − [I − 0.8 − 2·SENSO > 0]                  concentrato: chiude la porta,
                                                              ma un SENSO forte la riapre
  AZIONE'      = relu(I − 10·FASE)                            impulso all'inizio di ogni battito
  BATTITO'     = sin(2π·FASE), interpolato con 64 ReLU
  UMORE'       = 0.7·I + 0.3·SENSO
"""
from pathlib import Path

import numpy as np

F_HZ = 1.0          # battito interno, in Hz reali
MAX_DT = 2.0        # il processo taglia DT a questo valore
M = 1000.0          # costante grande per le porte logiche
A_SU, A_GIU, SOGLIA_NUOVO = 0.4, 0.05, 0.5
Q_MAX, Q_NOIA, K_NOIA, I_INIZIATIVA = 60.0, 15.0, 100.0, 0.5
I_GIU = 0.05
SOGLIA_CONC, K_SENSO = 0.8, 2.0
K_AZIONE = 10.0
NODI_BATTITO = 64

STATO = [
    ("DT", "ingresso_continuo"),
    ("SENSO", "ingresso_continuo"),
    ("F", "ingresso_a_richiesta"),
    ("EVENTO", "ingresso_a_richiesta"),
    ("FASE", "memoria_latente"),
    ("ABITUAZIONE", "memoria_latente"),
    ("QUIETE", "memoria_latente"),
    ("NOVITA", "memoria_latente"),
    ("INTENZIONE", "memoria_visibile"),
    ("ATTENZIONE", "uscita_continua"),
    ("AZIONE", "uscita_continua"),
    ("BATTITO", "uscita_continua"),
    ("UMORE", "uscita_continua"),
]
IDX = {nome: i for i, (nome, _) in enumerate(STATO)}
N = len(STATO)


def costruisci():
    units = []   # (tipo, nome, narra, {ingresso: peso}, bias, {uscita: peso})

    def u(tipo, nome, ingressi, bias, uscite, narra=0):
        units.append((tipo, nome, narra, ingressi, bias, uscite))

    u("relu", "tieni_senso", {"SENSO": 1}, 0, {"SENSO": 1})
    u("relu", "tieni_evento", {"EVENTO": 1}, 0, {"EVENTO": 1})
    u("relu", "fase_avanza", {"FASE": 1, "DT": F_HZ}, 0, {"FASE": 1})
    u("step", "fase_giro_1", {"FASE": 1, "DT": F_HZ}, -1, {"FASE": -1})
    u("step", "fase_giro_2", {"FASE": 1, "DT": F_HZ}, -2, {"FASE": -1})
    u("relu", "abitua", {"ABITUAZIONE": 1, "F": A_SU, "DT": -A_GIU}, 0, {"ABITUAZIONE": 1})
    u("relu", "abitua_tetto", {"ABITUAZIONE": 1, "F": A_SU, "DT": -A_GIU}, -1, {"ABITUAZIONE": -1})
    u("relu", "quiete_cresce", {"QUIETE": 1, "DT": 1, "F": -M}, 0, {"QUIETE": 1})
    u("relu", "quiete_tetto", {"QUIETE": 1, "DT": 1, "F": -M}, -Q_MAX, {"QUIETE": -1})
    u("step", "evento_nuovo", {"F": 1, "ABITUAZIONE": -1 / SOGLIA_NUOVO}, 0, {"NOVITA": 1}, narra=1)
    u("step", "evento_abituato", {"F": 1, "ABITUAZIONE": 1 / SOGLIA_NUOVO}, -2, {}, narra=1)
    u("relu", "adotta_intenzione", {"EVENTO": 1, "NOVITA": M}, -M, {"INTENZIONE": 1})
    u("relu", "intenzione_svanisce", {"INTENZIONE": 1, "DT": -I_GIU, "NOVITA": -M}, 0, {"INTENZIONE": 1})
    u("step", "iniziativa", {"QUIETE": 1, "INTENZIONE": -K_NOIA, "NOVITA": -M, "F": -M}, -Q_NOIA,
      {"INTENZIONE": I_INIZIATIVA, "QUIETE": -Q_NOIA}, narra=1)
    u("step", "concentrazione", {"INTENZIONE": 1, "SENSO": -K_SENSO}, -SOGLIA_CONC, {"ATTENZIONE": -1}, narra=2)
    u("relu", "azione", {"INTENZIONE": 1, "FASE": -K_AZIONE}, 0, {"AZIONE": 1})
    u("relu", "umore", {"INTENZIONE": 0.7, "SENSO": 0.3}, 0, {"UMORE": 1})
    griglia = np.arange(NODI_BATTITO + 1) / NODI_BATTITO
    pend = np.diff(np.sin(2 * np.pi * griglia)) / np.diff(griglia)
    prec = 0.0
    for k in range(NODI_BATTITO):
        u("relu", f"battito_{k:02d}", {"FASE": 1}, -griglia[k], {"BATTITO": pend[k] - prec})
        prec = pend[k]

    H = len(units)
    W1, b1, W2, b2 = np.zeros((H, N)), np.zeros(H), np.zeros((N, H)), np.zeros(N)
    for j, (_, _, _, ing, bias, usc) in enumerate(units):
        for k, w in ing.items():
            W1[j, IDX[k]] = w
        b1[j] = bias
        for k, w in usc.items():
            W2[IDX[k], j] += w
    b2[IDX["ATTENZIONE"]] = 1.0
    nascita = np.zeros(N)
    nascita[IDX["ATTENZIONE"]] = 1.0
    return units, W1, b1, W2, b2, nascita


def scrivi(percorso):
    units, W1, b1, W2, b2, nascita = costruisci()
    H = len(units)
    g = lambda v: f"{v:.17g}"
    righe = ["# Adam0 · pesi del nucleo cognitivo. Generato da nucleo/genera_pesi.py: non modificare a mano.",
             "ADAM0-PESI 1", "", f"STATO {N}"]
    righe += [f"{i} {nome} {ruolo}" for i, (nome, ruolo) in enumerate(STATO)]
    righe += ["", f"NASCOSTI {H}", "# indice tipo nome narra (1 = racconta quando si accende, 2 = anche quando si spegne)"]
    righe += [f"{j} {t} {nome} {narra}" for j, (t, nome, narra, *_r) in enumerate(units)]
    righe += ["", "W1"] + [" ".join(g(v) for v in riga) for riga in W1]
    righe += ["", "B1", " ".join(g(v) for v in b1)]
    righe += ["", "W2"] + [" ".join(g(v) for v in riga) for riga in W2]
    righe += ["", "B2", " ".join(g(v) for v in b2)]
    righe += ["", "NASCITA", " ".join(g(v) for v in nascita)]
    righe += ["", f"PARAMETRO max_dt {g(MAX_DT)}", "FINE", ""]
    Path(percorso).write_text("\n".join(righe))
    return N, H, int((W1 != 0).sum() + (W2 != 0).sum())


if __name__ == "__main__":
    dest = Path(__file__).parent / "pesi" / "adam0.pesi"
    n, h, nz = scrivi(dest)
    print(f"scritto {dest.relative_to(Path.cwd()) if dest.is_relative_to(Path.cwd()) else dest}: rete {n}-{h}-{n}, {nz} pesi non nulli")
