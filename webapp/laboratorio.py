"""Banco 08–10. La scheda conserva le attivazioni, il server solo i pesi comuni."""
import csv
import os
import re
import unicodedata
from functools import lru_cache
from pathlib import Path

import numpy as np

from experiments.exp08_sync import DIM, trasporto
from experiments.exp09_graft import CONDIZIONI
from experiments import exp11_incontro as e11
from nucleo import genera_pesi as g, ospite
from nucleo.anello import Anello
from nucleo.donatore import ARCHIVIO
from nucleo.genera_io import Io
from nucleo.innesto import Innesto, MLP, proiezioni


def sincrono(body):
    valori = body.get("state", [0] * len(DIM))
    impulsi = body.get("pulses", [None] * len(DIM))
    guadagno = float(body.get("gain", 1))
    if len(valori) != len(DIM) or len(impulsi) != len(DIM) or not -1 <= guadagno <= 1:
        raise ValueError("configurazione dell'anello non valida")
    iniziale = []
    stimoli = {}
    for i, n in enumerate(DIM):
        x = np.zeros(n)
        x[0] = float(valori[i])
        if impulsi[i] is not None:
            stimoli[i, 0] = float(impulsi[i])
        iniziale.append(x)
    if any(not -1 <= x[0] <= 1 for x in iniziale) or any(not -1 <= v <= 1 for v in stimoli.values()):
        raise ValueError("ampiezze fuori intervallo")
    a = Anello(trasporto(guadagno), iniziale)
    a.tick(stimoli, ordine=reversed(a.ordine) if body.get("reverse") else None)
    return {"state": [float(x[0]) for x in a.leggi()]}


def informazioni(body):
    if body.get("exp") == "09":
        righe = []
        for protocollo in ("standard", "difficile"):
            p = Path(__file__).resolve().parents[1] / "docs" / "risultati" / f"exp09-{protocollo}.csv"
            with p.open() as f:
                righe.extend(csv.DictReader(f))
        return {"available": ARCHIVIO.exists(), "rows": righe}
    if body.get("exp") != "10":
        raise ValueError("esperimento sconosciuto")
    neuroni = g.stato(Io())
    ruoli = [r for _, r in neuroni]
    return {"available": ARCHIVIO.exists(), "n": len(neuroni),
            "ic": ruoli.count("ingresso_continuo"), "id": ruoli.count("ingresso_a_richiesta"),
            "o": ruoli.count("uscita_continua")}


@lru_cache(maxsize=1)
def _donatori():
    q = MLP.qwen()
    rng, progetto, _ = np.random.SeedSequence(0).spawn(3)
    return q, q.casuale(np.random.default_rng(rng)), proiezioni(np.random.default_rng(progetto), q.d)


@lru_cache(maxsize=5)
def _innesto(nome):
    if nome not in CONDIZIONI:
        raise ValueError("condizione sconosciuta")
    if nome == "ospite":
        return None
    if not ARCHIVIO.exists():
        raise ValueError("esegui make donatore per abilitare l'innesto")
    q, casuale, progetto = _donatori()
    donor = casuale if nome.startswith("casuale") else q
    return Innesto.prepara(donor, progetto, nome.endswith("adattato"))


def _riapri(body, p, nome):
    # Liste sparse di coppie indice, valore. Nessun percorso, oggetto eseguibile o
    # stato di altre schede passa attraverso l'API.
    stato = body.get("state")
    if stato is not None:
        if not isinstance(stato, (list, tuple)) or len(stato) != 2:
            raise ValueError("servono entrambi gli strati")
        vettori = []
        for coppie, n in zip(stato, (len(p.nascita), len(p.soglia))):
            x = np.zeros(n)
            if not isinstance(coppie, (list, tuple)) or len(coppie) > n:
                raise ValueError("troppe attivazioni")
            for i, v in coppie:
                if type(i) is not int or not 0 <= i < n or not -1000 <= float(v) <= 1000:
                    raise ValueError("attivazione non valida")
                x[i] = v
            vettori.append(x)
        stato = vettori
    cpu, ram = float(body["cpu"]), float(body["ram"])
    if not 0 <= cpu <= 1 or not 0 <= ram <= 1:
        raise ValueError("carichi fuori intervallo")
    i = p.nomi
    sensi = {(0, i["CPU"]): cpu, (0, i["RAM"]): ram, (0, i["DT"]): .05}
    return ospite.crea(_innesto(nome), pesi=p, stato=stato), sensi


def _salva(anello):
    return [[(int(i), float(x[i])) for i in np.flatnonzero(x)] for x in anello.leggi()]


def trapianto(body):
    p = ospite.originali()
    a, sensi = _riapri(body, p, body["condition"])
    giri = int(body.get("steps", 1))
    if not 1 <= giri <= 32:
        raise ValueError("scegli da 1 a 32 giri")
    risultati = []
    controllo = {(0, p.nomi["CPU"]): .5, (0, p.nomi["RAM"]): .5, (0, p.nomi["DT"]): .05}
    for t in range(giri):
        stimoli = dict(sensi)
        if t == 0 and body.get("event"):
            stimoli[0, p.nomi["F"]] = 1
            stimoli[0, p.nomi["EVENTO"]] = .3
        a.tick(stimoli)
        a.tick(controllo)
        risultati.append(a.leggi(0)[p.z].tolist())
    return {"state": _salva(a), "z": risultati}


def _lettere(testo, i):
    if not isinstance(testo, str) or len(testo) > 160:
        raise ValueError("messaggio troppo lungo")
    senza_accenti = "".join(c for c in unicodedata.normalize("NFD", testo.lower())
                            if not unicodedata.combining(c))
    parole = re.findall("[a-z]+", senza_accenti)
    if testo and not parole:
        raise ValueError("scrivi almeno una parola")
    for parola in parole:
        for c in parola:
            yield i[g.car(c)]
        yield i["CAR_spazio"]
    if parole:
        yield i["CAR_invio"]


def dialogo(body):
    """Un turno in tempo simulato. Si decodificano soltanto i neuroni della voce."""
    p = ospite.dialogo()
    i = p.nomi
    innestato = bool(body.get("graft"))
    a, sensi = _riapri(body, p, "qwen_adattato" if innestato else "ospite")
    filo = body.get("wire", "diretto")
    if filo not in ("diretto", "muto", "invertito", "replica"):
        raise ValueError("ritorno sconosciuto")
    replica = body.get("replay")
    if replica not in (0, 1, None):
        raise ValueError("fase della replica non valida")
    lettere = list(_lettere(body.get("text", ""), i))
    speciali = {nome: c for c, nome in g.SPECIALI.items()}
    voce = [(j, speciali.get(nome[5:], nome[5:])) for nome, j in i.items() if nome.startswith("VOCE_")]
    for pos, cifra in enumerate(str(os.getpid())):
        sensi[0, i[f"PID_{pos}_{cifra}"]] = 1
    for nome, valore in [("SENSORI", 1), ("SIMULATO", 1), ("INNESTO", int(innestato))]:
        sensi[0, i[nome]] = valore
    frasi, frase, pausa, indice = [], "", 0, 0
    s = a.leggi(0)
    # Il tempo del banco è simulato. Una richiesta di silenzio fa solo avanzare
    # il clock di almeno 16 secondi, senza suggerire alcuna azione alla rete.
    silenzio = 320 if body.get("quiet") else 0
    for giro in range(silenzio + 600):
        if replica is None:
            replica = int(s[i["SONDA"]])
        for fase in range(2):
            stimoli = dict(sensi)
            bit = s[i["SONDA"]]
            stimoli[0, i["RITORNO"]] = {"diretto": bit, "muto": 0, "invertito": 1-bit, "replica": replica}[filo]
            if fase == 0 and indice < len(lettere) and s[i["ATTENZIONE"]] >= .5 and s[i["TURNO"]] < .5:
                stimoli[0, i["FT"]] = 1
                stimoli[0, lettere[indice]] = 1
                indice += 1
            a.tick(stimoli)
            s = a.leggi(0)
        replica = 1 - replica
        if s[i["PARLA"]] > .5:
            frase += max(voce, key=lambda jc: s[jc[0]])[1]
        if frase and s[i["PARLANDO"]] < .5:
            frasi.append(frase)
            frase = ""
        pausa = pausa + 1 if indice == len(lettere) and not s[i["TURNO"]] else 0
        if pausa >= 10 and giro + 1 >= silenzio:
            break
    else:
        raise ValueError("il turno ha superato il limite di durata")
    osservati = ("SONDA", "CONFERME", "VERIFICATO", "PROVATO", "SEGUITA", "CONOSCO",
                 "REGISTRATO", "MCPU", "MRAM")
    return {"state": _salva(a), "replay": replica if filo == "replica" else None,
            "steps": giro + 1, "phrases": frasi, "probe": {k: float(s[i[k]]) for k in osservati}}


def incontro(body):
    """Banco 11. La previsione topologica e la misura sugli stessi tick."""
    L, d = int(body.get("L", 4)), int(body.get("d", 1))
    if not 2 <= L <= 8 or not 1 <= d <= 2 * L:
        raise ValueError("scegli L da 2 a 8 e d da 1 a 2L")
    arco = body.get("link")
    if arco is not None:
        arco = (int(arco[0]), int(arco[1]))
        if arco not in e11.collegamenti(L):
            raise ValueError("arco non valido")
    k = body.get("probe")
    sonda = (0,) if k is None else (0, int(k))
    if not all(0 <= i < L for i in sonda) or len(set(sonda)) != len(sonda):
        raise ValueError("seconda fase non valida")
    famiglia = body.get("family", "conteggio")
    if famiglia not in e11.FAMIGLIE:
        raise ValueError("famiglia di pesi sconosciuta")
    T_max = d + 3 * L
    primo, possibile = e11.previsione(L, d, arco, sonda, T_max)
    storia, _ = e11.raggiungibili(L, d, arco, T_max)
    rng = np.random.default_rng(int(body.get("seed", 0)) % 2**32)
    esiti = e11.misura(L, d, arco, [sonda], T_max, rng, famiglia, ordine_casuale=True)[sonda]
    righe = [{"t": t, "b1": sorted(r1), "b2": sorted(r2), "possible": possibile[t],
              "correct": int(esiti[t][0]), "margin": float(esiti[t][1])} for t, r1, r2 in storia if t <= T_max]
    return {"first": primo, "period": e11.periodo(L, arco), "probe": list(sonda), "rows": righe}
