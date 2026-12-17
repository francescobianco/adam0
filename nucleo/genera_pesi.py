"""Genera i pesi del nucleo cognitivo Adam0 (nucleo/pesi/adam0.pesi).

Il nucleo è UNA rete chiusa ad anello: uno strato di taglio, uno strato nascosto (ReLU o
soglia), di nuovo lo strato di taglio. I pesi non sono addestrati: ogni neurone nascosto è
una regola leggibile, scritta qui per ragionamento.

ORGANI DEL NUCLEO (come nella versione precedente)

  ingressi continui    DT (tempo reale dall'ultimo giro), SENSO (valore del mondo),
                       CPU, RAM, GPU (il corpo: carico della macchina su cui gira, da 0 a 1)
  ingressi a richiesta F, EVENTO (eventi puntuali, /evento)
  memoria latente      FASE (ritmo a 1 Hz reale), ABITUAZIONE, QUIETE, NOVITA
  memoria visibile     INTENZIONE
  uscite continue      ATTENZIONE (la maschera della porta), AZIONE, BATTITO, UMORE

  FASE'        = (FASE + DT) mod 1
  ABITUAZIONE' = clip(A + 0.4·F − 0.05·DT, 0, 1)
  NOVITA'      = [F − 2·A > 0]
  INTENZIONE'  = 1 se ZITTO; EVENTO se NOVITA; altrimenti max(I − 0.05·DT, 0); + 0.5·INIZIATIVA
  INIZIATIVA   = [QUIETE − 15 − 100·I > 0], solo se nessun evento, nessuna lettera, nessun ZITTO
  QUIETE'      = 0 se arriva un evento o una lettera, altrimenti min(QUIETE + DT, 60); − 15 se INIZIATIVA
  ATTENZIONE'  = 1 − [I − 0.8 − 2·SENSO > 0]
  AZIONE'      = relu(I − 10·FASE)     BATTITO' = sin(2π·FASE)     UMORE' = 0.7·I + 0.3·SENSO

L'ORECCHIO: il testo entra come input a richiesta, una lettera per giro

  FT, CAR_a…CAR_z, CAR_spazio, CAR_invio   scritti dal processo solo se ATTENZIONE è aperta
  L_0…L_8      quante lettere ha la parola in corso (uno solo acceso)
  W_p_c        la parola in corso: lettera c in posizione p (al massimo 8 lettere)
  ECO_p_c      l'ultima parola sentita, copiata alla fine di ogni parola
  sente_X      riconosce una parola intera (ciao, chi, grazie, stai, zitto) quando finisce
  RICON        nel messaggio c'era almeno una parola conosciuta
  PAROLA, DIFF l'ultima parola non era vuota; quante lettere la distinguono dalla precedente

LA VOCE: un nastro di frasi scritto nei pesi, letto a 12 lettere al secondo reali

  DIRE_k       richiesta di dire la frase k; aspetta che la voce sia libera, con priorità
  P_j          puntatore al carattere j del nastro (uno solo acceso, o nessuno)
  E_p          puntatore all'eco: la voce ripete l'ultima parola, lettera per lettera
  VF, TICK     fase della voce: TICK = 1 quando è ora della lettera successiva
  VOCE_c       uscita: la lettera detta in questo giro    PARLA: c'è una lettera nuova
  PARLANDO     uscita: la voce è occupata

  Cosa può dire, e quando:
    ciao                       -> "ciao! sono adam0."
    chi (sei)                  -> "una rete chiusa che gira per sempre."
    grazie                     -> "prego."
    (come) stai                -> secondo l'UMORE: tutto preso / sto bene / tranquillo
    macchina                   -> secondo la CPU: corre / lavora / riposa
    la CPU supera 0,85         -> "sto faticando." (FATICA resta accesa finché non scende sotto 0,7)
    la RAM supera 0,9          -> "la memoria scarseggia." (STRETTA fino a sotto 0,85)
    zitto                      -> INTENZIONE = 1: si concentra e chiude la porta
    nessuna parola conosciuta  -> "non capisco: <ultima parola>?"
    ... e la stessa di prima   -> "me l'hai detto prima."
    l'attenzione si chiude     -> "mi concentro, aspetta."   si riapre -> "eccomi."
    un /evento nuovo           -> "cosa succede?"            iniziativa -> "mi annoio."

È un automa che parla, non una rete che capisce: ogni risposta è prevista da una regola.
"""
from pathlib import Path

import numpy as np

F_HZ = 1.0
MAX_DT = 2.0
M = 1000.0
A_SU, A_GIU, SOGLIA_NUOVO = 0.4, 0.05, 0.5
Q_MAX, Q_NOIA, K_NOIA, I_INIZIATIVA = 60.0, 15.0, 100.0, 0.5
I_GIU = 0.05
SOGLIA_CONC, K_SENSO = 0.8, 2.0
K_AZIONE = 10.0
NODI_BATTITO = 64

LETTERE = "abcdefghijklmnopqrstuvwxyz"
LMAX = 8
VOCE_HZ = 12.0      # lettere al secondo reali
SPECIALI = {" ": "spazio", ".": "punto", ",": "virgola", "!": "esclamativo", "?": "domanda",
            ":": "duepunti", "'": "apostrofo"}
UMORE_ALTO, UMORE_BASSO = 0.6, 0.2
CPU_ALTA, CPU_BASSA = 0.7, 0.3                 # bande della risposta a "macchina"
FATICA_SU, FATICA_GIU = 0.85, 0.7             # isteresi: si accende sopra, si spegne sotto
STRETTA_SU, STRETTA_GIU = 0.9, 0.85

# Frasi in ordine di priorità: la prima in attesa parla per prima.
FRASI = [
    ("conc_on", "mi concentro, aspetta."),
    ("conc_off", "eccomi."),
    ("stai_alto", "sono tutto preso, ma ci sono."),
    ("stai_medio", "sto bene, grazie."),
    ("stai_basso", "tranquillo, un po' annoiato."),
    ("fatica", "sto faticando."),
    ("memoria", "la memoria scarseggia."),
    ("mac_alto", "la macchina corre, la sento calda."),
    ("mac_medio", "la macchina lavora."),
    ("mac_basso", "la macchina riposa."),
    ("ciao", "ciao! sono adam0."),
    ("chi", "una rete chiusa che gira per sempre."),
    ("prego", "prego."),
    ("noncapisco", "non capisco: "),
    ("giadetto", "me l'hai detto prima."),
    ("cosa", "cosa succede?"),
    ("annoio", "mi annoio."),
]
PAROLE = {"ciao": "ciao", "chi": "chi", "grazie": "prego"}   # parola -> frase

NUCLEO = [
    ("DT", "ingresso_continuo"), ("SENSO", "ingresso_continuo"),
    ("CPU", "ingresso_continuo"), ("RAM", "ingresso_continuo"), ("GPU", "ingresso_continuo"),
    ("F", "ingresso_a_richiesta"), ("EVENTO", "ingresso_a_richiesta"),
    ("FASE", "memoria_latente"), ("ABITUAZIONE", "memoria_latente"),
    ("QUIETE", "memoria_latente"), ("NOVITA", "memoria_latente"),
    ("INTENZIONE", "memoria_visibile"),
    ("ATTENZIONE", "uscita_continua"), ("AZIONE", "uscita_continua"),
    ("BATTITO", "uscita_continua"), ("UMORE", "uscita_continua"),
]


def voce(c):
    return "VOCE_" + SPECIALI.get(c, c)


def car(c):
    return "CAR_" + c


def nastro(frasi=FRASI):
    """Il nastro della voce: tutte le frasi una dopo l'altra, più il '?' che chiude l'eco."""
    celle, inizio = [], {}
    for k, testo in frasi + [("eco_fine", "?")]:
        inizio[k] = len(celle)
        for i, c in enumerate(testo):
            celle.append((k, c, i == len(testo) - 1))
    return celle, inizio


def stato(profilo=None):
    frasi = FRASI if profilo is None else profilo.frasi
    lmax = LMAX if profilo is None else profilo.lmax
    s = list(NUCLEO)
    s += [("FT", "ingresso_a_richiesta")]
    s += [(car(c), "ingresso_a_richiesta") for c in LETTERE + "_"]  # '_' segnaposto, sostituito sotto
    s = [x for x in s if x[0] != "CAR__"] + [("CAR_spazio", "ingresso_a_richiesta"), ("CAR_invio", "ingresso_a_richiesta")]
    s += [(f"L_{p}", "memoria_latente") for p in range(lmax + 1)]
    s += [(f"W_{p}_{c}", "memoria_latente") for p in range(lmax) for c in LETTERE]
    s += [(f"ECO_{p}_{c}", "memoria_latente") for p in range(lmax) for c in LETTERE]
    s += [(n, "memoria_latente") for n in ["RICON", "PAROLA", "DIFF", "STAI", "ZITTO", "MACCHINA", "FATICA", "STRETTA", "VF", "TICK"]]
    s += [(f"DIRE_{k}", "memoria_latente") for k, _ in frasi]
    celle, _ = nastro(frasi)
    s += [(f"P_{j}", "memoria_latente") for j in range(len(celle))]
    s += [(f"E_{p}", "memoria_latente") for p in range(lmax)]
    caratteri = sorted(set(LETTERE) | {c for _, t in frasi for c in t} | {"?"})
    s += [(voce(c), "uscita_continua") for c in caratteri]
    s += [("PARLA", "uscita_continua"), ("PARLANDO", "uscita_continua")]
    if profilo is not None:
        s += profilo.stato()
    return s


STATO = stato()
IDX = {nome: i for i, (nome, _) in enumerate(STATO)}
N = len(STATO)
assert len(IDX) == N


def costruisci(profilo=None):
    frasi = FRASI if profilo is None else profilo.frasi
    lmax = LMAX if profilo is None else profilo.lmax
    idx = {nome: i for i, (nome, _) in enumerate(stato(profilo))}
    units = []

    def u(tipo, nome, ingressi, bias, uscite, narra=0):
        units.append((tipo, nome, narra, dict(ingressi), bias, dict(uscite)))

    def somma(*dizionari):
        out = {}
        for d in dizionari:
            for k, v in d.items():
                out[k] = out.get(k, 0) + v
        return out

    TERM = {"CAR_spazio": 1, "CAR_invio": 1}
    LET = {car(c): 1 for c in LETTERE}
    TUTTI = somma(LET, TERM)
    celle, inizio = nastro(frasi)
    P = lambda j: f"P_{j}"
    BUSY = somma({P(j): 1 for j in range(len(celle))}, {f"E_{p}": 1 for p in range(lmax)})
    if profilo is not None:
        BUSY = {"PARLANDO": 1}
    EMETTE = lambda c: {voce(c): 1, "PARLA": 1, "PARLANDO": 1}

    # ---------------------------------------------------------------- il nucleo
    u("relu", "tieni_senso", {"SENSO": 1}, 0, {"SENSO": 1})
    u("relu", "tieni_evento", {"EVENTO": 1}, 0, {"EVENTO": 1})
    u("relu", "fase_avanza", {"FASE": 1, "DT": F_HZ}, 0, {"FASE": 1})
    u("step", "fase_giro_1", {"FASE": 1, "DT": F_HZ}, -1, {"FASE": -1})
    u("step", "fase_giro_2", {"FASE": 1, "DT": F_HZ}, -2, {"FASE": -1})
    u("relu", "abitua", {"ABITUAZIONE": 1, "F": A_SU, "DT": -A_GIU}, 0, {"ABITUAZIONE": 1})
    u("relu", "abitua_tetto", {"ABITUAZIONE": 1, "F": A_SU, "DT": -A_GIU}, -1, {"ABITUAZIONE": -1})
    u("relu", "quiete_cresce", {"QUIETE": 1, "DT": 1, "F": -M, "FT": -M}, 0, {"QUIETE": 1})
    u("relu", "quiete_tetto", {"QUIETE": 1, "DT": 1, "F": -M, "FT": -M}, -Q_MAX, {"QUIETE": -1})
    u("step", "evento_nuovo", {"F": 1, "ABITUAZIONE": -1 / SOGLIA_NUOVO}, 0, {"NOVITA": 1}, narra=1)
    u("step", "evento_abituato", {"F": 1, "ABITUAZIONE": 1 / SOGLIA_NUOVO}, -2, {}, narra=1)
    u("relu", "adotta_intenzione", {"EVENTO": 1, "NOVITA": M, "ZITTO": -M}, -M, {"INTENZIONE": 1})
    u("relu", "intenzione_svanisce", {"INTENZIONE": 1, "DT": -I_GIU, "NOVITA": -M, "ZITTO": -M}, 0, {"INTENZIONE": 1})
    u("step", "zitto_concentrati", {"ZITTO": 1}, -0.5, {"INTENZIONE": 1})
    INIZ = {"QUIETE": 1, "INTENZIONE": -K_NOIA, "NOVITA": -M, "F": -M, "FT": -M, "ZITTO": -M}
    u("step", "iniziativa", INIZ, -Q_NOIA, {"INTENZIONE": I_INIZIATIVA, "QUIETE": -Q_NOIA}, narra=1)
    u("step", "concentrazione", {"INTENZIONE": 1, "SENSO": -K_SENSO}, -SOGLIA_CONC, {"ATTENZIONE": -1}, narra=2)
    u("relu", "azione", {"INTENZIONE": 1, "FASE": -K_AZIONE}, 0, {"AZIONE": 1})
    u("relu", "umore", {"INTENZIONE": 0.7, "SENSO": 0.3}, 0, {"UMORE": 1})
    griglia = np.arange(NODI_BATTITO + 1) / NODI_BATTITO
    pend = np.diff(np.sin(2 * np.pi * griglia)) / np.diff(griglia)
    prec = 0.0
    for k in range(NODI_BATTITO):
        u("relu", f"battito_{k:02d}", {"FASE": 1}, -griglia[k], {"BATTITO": pend[k] - prec})
        prec = pend[k]

    # ---------------------------------------------------------------- l'orecchio
    for p in range(lmax):
        u("step", f"conta_{p}", somma({f"L_{p}": 1}, LET), -1.5, {f"L_{p + 1}": 1})
    u("step", "parola_piena", somma({f"L_{lmax}": 1}, LET), -1.5, {f"L_{lmax}": 1})
    for p in range(lmax + 1):
        u("step", f"conta_tieni_{p}", somma({f"L_{p}": 1}, {k: -1 for k in TUTTI}), -0.5, {f"L_{p}": 1})
    u("step", "parola_finita", TERM, -0.5, {"L_0": 1})
    for p in range(lmax):
        for c in LETTERE:
            w, e = f"W_{p}_{c}", f"ECO_{p}_{c}"
            u("step", f"scrivi_{p}_{c}", {f"L_{p}": 1, car(c): 1}, -1.5, {w: 1})
            u("step", f"tieni_{p}_{c}", somma({w: 1}, {k: -1 for k in TERM}), -0.5, {w: 1})
            u("step", f"eco_copia_{p}_{c}", somma({w: 1}, TERM), -1.5, {e: 1})
            u("step", f"eco_tieni_{p}_{c}", somma({e: 2, "L_0": 1}, {k: -1 for k in TERM}), -1.5, {e: 1})
            u("step", f"uguale_{p}_{c}", somma({w: 1, e: 1, "L_0": -1}, TERM), -2.5, {"DIFF": -2})
    W_ALL = {f"W_{p}_{c}": 1 for p in range(lmax) for c in LETTERE}
    E_ALL = {f"ECO_{p}_{c}": 1 for p in range(lmax) for c in LETTERE}
    GATE_FINE = somma({k: M for k in TERM}, {"L_0": -M})
    u("relu", "lettere_parola", somma(W_ALL, GATE_FINE), -M, {"DIFF": 1})
    u("relu", "lettere_eco", somma(E_ALL, GATE_FINE), -M, {"DIFF": 1})
    u("step", "parola_non_vuota", somma(TERM, {"L_0": -1}), -0.5, {"PAROLA": 1})
    u("step", "ricorda_riconosciuta", {"RICON": 1, "CAR_invio": -3}, -0.5, {"RICON": 1})

    def parola(w):
        return somma({f"W_{k}_{c}": 1 for k, c in enumerate(w)}, {f"L_{len(w)}": 1}, TERM), len(w) + 2

    def richiesta(nome, chiave, ingressi, bias, narra=0, extra=None):
        uscite = {f"DIRE_{chiave}": 1}
        uscite.update(extra or {})
        u("step", nome, somma(ingressi, {f"DIRE_{chiave}": -M}), bias, uscite, narra)

    if profilo is not None:
        profilo.regole(u, parola, richiesta, LET, TERM, INIZ)
    else:
        for w, frase in PAROLE.items():
            ing, n = parola(w)
            u("step", f"sente_{w}", ing, -n + 0.5, {"RICON": 1}, narra=1)
            richiesta(f"risponde_{w}", frase, ing, -n + 0.5)
        for w, uscita in [("stai", "STAI"), ("zitto", "ZITTO"), ("macchina", "MACCHINA")]:
            ing, n = parola(w)
            u("step", f"sente_{w}", ing, -n + 0.5, {"RICON": 1, uscita: 1}, narra=1)
    # "stai": la risposta dipende dall'UMORE. Tre soglie a scalino, risposte esclusive per differenza.
    attesa_stai = {"DIRE_stai_alto": -M, "DIRE_stai_medio": -M, "DIRE_stai_basso": -M}
    u("step", "stai_sopra_alto", somma({"STAI": M, "UMORE": 1}, attesa_stai), -M - UMORE_ALTO,
      {"DIRE_stai_alto": 1, "DIRE_stai_medio": -1})
    u("step", "stai_sopra_basso", somma({"STAI": M, "UMORE": 1}, attesa_stai), -M - UMORE_BASSO,
      {"DIRE_stai_medio": 1, "DIRE_stai_basso": -1})
    u("step", "stai_sempre", somma({"STAI": M}, attesa_stai), -M + 0.5, {"DIRE_stai_basso": 1})
    # "macchina": la risposta dipende dalla CPU, con la stessa costruzione a scalini
    attesa_mac = {"DIRE_mac_alto": -M, "DIRE_mac_medio": -M, "DIRE_mac_basso": -M}
    u("step", "macchina_sopra_alta", somma({"MACCHINA": M, "CPU": 1}, attesa_mac), -M - CPU_ALTA,
      {"DIRE_mac_alto": 1, "DIRE_mac_medio": -1})
    u("step", "macchina_sopra_bassa", somma({"MACCHINA": M, "CPU": 1}, attesa_mac), -M - CPU_BASSA,
      {"DIRE_mac_medio": 1, "DIRE_mac_basso": -1})
    u("step", "macchina_sempre", somma({"MACCHINA": M}, attesa_mac), -M + 0.5, {"DIRE_mac_basso": 1})
    # il corpo: soglie con isteresi in un solo neurone, e una frase quando si accendono
    u("step", "fatica", {"CPU": 1, "FATICA": FATICA_SU - FATICA_GIU}, -FATICA_SU, {"FATICA": 1}, narra=2)
    richiesta("dice_fatica", "fatica", {"CPU": 1, "FATICA": -M}, -FATICA_SU)
    u("step", "memoria_stretta", {"RAM": 1, "STRETTA": STRETTA_SU - STRETTA_GIU}, -STRETTA_SU, {"STRETTA": 1}, narra=2)
    richiesta("dice_memoria", "memoria", {"RAM": 1, "STRETTA": -M}, -STRETTA_SU)
    # fine del messaggio senza parole conosciute
    if profilo is None:
        fine_ignota = {"CAR_invio": M, "RICON": -M, "PAROLA": M}
        richiesta("non_capisce", "noncapisco", somma(fine_ignota, {"DIFF": 1}), -2 * M - 0.5, narra=1)
        richiesta("gia_sentita", "giadetto", somma(fine_ignota, {"DIFF": -1}), -2 * M + 0.5, narra=1)
    # il corpo che parla
    richiesta("dice_concentrato", "conc_on", {"INTENZIONE": 1, "SENSO": -K_SENSO, "ATTENZIONE": M}, -SOGLIA_CONC - M)
    richiesta("dice_eccomi", "conc_off", {"INTENZIONE": -1, "SENSO": K_SENSO, "ATTENZIONE": -M}, SOGLIA_CONC + 1e-9)
    richiesta("dice_cosa", "cosa", {"F": 1, "ABITUAZIONE": -1 / SOGLIA_NUOVO}, 0)
    if profilo is None:
        richiesta("dice_noia", "annoio", INIZ, -Q_NOIA)

    # ---------------------------------------------------------------- la voce
    u("relu", "voce_fase", {"VF": 1, "DT": VOCE_HZ}, 0, {"VF": 1})
    for k in range(1, int(np.ceil(VOCE_HZ * MAX_DT)) + 1):
        u("step", f"voce_giro_{k}", {"VF": 1, "DT": VOCE_HZ}, -k, {"VF": -1, **({"TICK": 1} if k == 1 else {})})
    chiavi = [k for k, _ in frasi]
    for i, k in enumerate(chiavi):
        prima = {f"DIRE_{h}": 1 for h in chiavi[:i]}
        u("step", f"aspetta_{k}", somma({f"DIRE_{k}": M}, BUSY, prima), -M - 0.5, {f"DIRE_{k}": 1})
        j0 = inizio[k]
        u("step", f"inizia_{k}", somma({f"DIRE_{k}": 1}, {h: -2 for h in prima}, {h: -M for h in BUSY}), -0.5,
          somma({P(j0): 1}, EMETTE(celle[j0][1])))
    for j, (k, c, ultima) in enumerate(celle):
        u("step", f"nastro_tieni_{j}", {P(j): 1, "TICK": -1}, -0.5, {P(j): 1, "PARLANDO": 1})
        if not ultima:
            u("step", f"nastro_avanti_{j}", {P(j): 1, "TICK": 1}, -1.5, somma({P(j + 1): 1}, EMETTE(celle[j + 1][1])))
        elif k == "noncapisco":
            for c2 in LETTERE:   # dopo "non capisco: " parte l'eco
                u("step", f"eco_parte_{c2}", {P(j): 1, "TICK": 1, f"ECO_0_{c2}": 1}, -2.5,
                  somma({"E_0": 1}, EMETTE(c2)))
    jq = inizio["eco_fine"]
    for p in range(lmax):
        u("step", f"eco_tieni_voce_{p}", {f"E_{p}": 1, "TICK": -1}, -0.5, {f"E_{p}": 1, "PARLANDO": 1})
        dopo = {f"ECO_{p + 1}_{c}": 1 for c in LETTERE} if p + 1 < lmax else {}
        for c in (LETTERE if p + 1 < lmax else ""):
            u("step", f"eco_avanti_{p}_{c}", {f"E_{p}": 1, "TICK": 1, f"ECO_{p + 1}_{c}": 1}, -2.5,
              somma({f"E_{p + 1}": 1}, EMETTE(c)))
        u("step", f"eco_finita_{p}", somma({f"E_{p}": 1, "TICK": 1}, {k: -1 for k in dopo}), -1.5,
          somma({P(jq): 1}, EMETTE("?")))

    if profilo is not None:
        profilo.voce(u, celle, inizio, EMETTE)
    H = len(units)
    W1, b1, W2, b2 = {}, np.zeros(H), {}, np.zeros(len(idx))
    for j, (_, _, _, ing, bias, usc) in enumerate(units):
        for k, w in ing.items():
            if w:
                W1[(j, idx[k])] = W1.get((j, idx[k]), 0) + w
        b1[j] = bias
        for k, w in usc.items():
            if w:
                W2[(idx[k], j)] = W2.get((idx[k], j), 0) + w
    b2[idx["ATTENZIONE"]] = 1.0
    nascita = np.zeros(len(idx))
    nascita[idx["ATTENZIONE"]] = 1.0
    nascita[idx["L_0"]] = 1.0
    return units, W1, b1, W2, b2, nascita


def densa(W, righe, colonne):
    A = np.zeros((righe, colonne))
    for (i, j), v in W.items():
        A[i, j] = v
    return A


def scrivi(percorso, profilo=None):
    neuroni = stato(profilo)
    n = len(neuroni)
    if len({k for k, _ in neuroni}) != n:
        raise ValueError("nomi dei neuroni duplicati")
    units, W1, b1, W2, b2, nascita = costruisci(profilo)
    H = len(units)
    g = lambda v: f"{v:.17g}"
    righe = ["# Adam0 · pesi del nucleo cognitivo. Generato da nucleo/genera_pesi.py: non modificare a mano.",
             "ADAM0-PESI 2", "", f"STATO {n}"]
    righe += [f"{i} {nome} {ruolo}" for i, (nome, ruolo) in enumerate(neuroni)]
    righe += ["", f"NASCOSTI {H}", "# indice tipo nome narra (1 = racconta quando si accende, 2 = anche quando si spegne)"]
    righe += [f"{j} {t} {nome} {narra}" for j, (t, nome, narra, *_r) in enumerate(units)]
    righe += ["", f"W1 {len(W1)}", "# nascosto ingresso peso"]
    righe += [f"{j} {i} {g(v)}" for (j, i), v in sorted(W1.items())]
    righe += ["", "B1"] + [" ".join(g(v) for v in b1)]
    righe += ["", f"W2 {len(W2)}", "# uscita nascosto peso"]
    righe += [f"{i} {j} {g(v)}" for (i, j), v in sorted(W2.items())]
    righe += ["", "B2", " ".join(g(v) for v in b2)]
    righe += ["", "NASCITA", " ".join(g(v) for v in nascita)]
    righe += ["", f"PARAMETRO max_dt {g(MAX_DT)}", "FINE", ""]
    Path(percorso).write_text("\n".join(righe))
    return n, H, len(W1) + len(W2)


if __name__ == "__main__":
    dest = Path(__file__).parent / "pesi" / "adam0.pesi"
    n, h, nz = scrivi(dest)
    print(f"scritto pesi/adam0.pesi: rete {n}-{h}-{n}, {nz} pesi non nulli")
