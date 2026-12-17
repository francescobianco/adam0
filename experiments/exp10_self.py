"""Esperimento 10 · Dialogo, riscontro di un'azione e memoria del processo C reale."""
import argparse
import subprocess
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from nucleo.donatore import ARCHIVIO


ROOT = Path(__file__).resolve().parents[1]
NUCLEO = ROOT / "nucleo"
PESI = NUCLEO / "pesi" / "adam0-io.pesi"
CACHE = ARCHIVIO.with_suffix(".bin")


@dataclass
class Prova:
    pid: int
    log: list
    nomi: list
    tracce: dict

    @property
    def voce(self):
        return [r.split("adam0> ", 1)[1] for r in self.log if "adam0> " in r]

    def neurone(self, nome, fase="T"):
        return self.tracce[fase][:, 2 + self.nomi.index(nome)]


def prepara():
    subprocess.run(["make", "-s", "-C", str(NUCLEO), f"PYTHON={sys.executable}",
                    "adam0", "pesi/adam0-io.pesi"], check=True)


def esegui(stato, battute, giri, *, dt=.05, circuito=None, sincrono=True, pesi=PESI):
    """Un copione in tempo simulato. Il chiamante sceglie una memoria isolata."""
    with tempfile.TemporaryDirectory() as cartella:
        copione = Path(cartella) / "copione.txt"
        copione.write_text("".join(f"{g} {msg}\n" for g, msg in battute))
        cmd = [str(NUCLEO / "adam0"), "--semplice", "--traccia", "--dt-simulato", str(dt),
               "--giri", str(giri), "--pesi", str(pesi), "--stato", str(stato), "--copione", str(copione)]
        if sincrono:
            cmd.append("--sincrono")
        if circuito:
            cmd.extend(["--innesto", str(circuito)])
        with subprocess.Popen(cmd, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                              stderr=subprocess.PIPE, text=True) as proc:
            testo, errori = proc.communicate()
            if proc.returncode or errori:
                raise RuntimeError(errori or f"uscita del processo con codice {proc.returncode}")
    righe = testo.splitlines()
    nomi = next(r.split()[2:] for r in righe if r.startswith("# nomi"))
    log = [r[2:] for r in righe if r.startswith("# [")]
    tracce = {f: np.array([np.fromstring(r[2:], sep=" ") for r in righe if r.startswith(f + " ")])
              for f in ("SIT" if sincrono else "ST")}
    return Prova(proc.pid, log, nomi, tracce)


DIALOGO = [
    (1, "Chi sei?"), (180, "Mi chiamo Ada"), (240, "Come mi chiamo?"),
    (310, "Qual è il tuo PID?"), (420, "Sei cosciente?"),
    (610, "Verifica il segnale"), (720, "/ritorno muto"), (810, "E ora?"),
    (920, "/ritorno invertito"), (930, "E ora?"), (1040, "/ritorno diretto"), (1130, "E ora?"),
]
RISVEGLIO = [
    (1, "Hai dormito?"), (100, "Chi sono io?"), (180, "Qual è il tuo PID?"),
    (300, "Dimentica il mio nome"), (410, "Come mi chiamo?"),
    (540, "Il tuo primo PID?"), (660, "Sei lo stesso processo?"),
]
REPLICA = [
    (1, "/ritorno replica"), (8, "Verifica il segnale"), (109, "Fai una prova"),
    (308, "/ritorno diretto"), (398, "Cambia ritmo"),
]
AUTONOMO = [
    (1, "/ritorno replica"), (560, "/ritorno diretto"),
    (700, "Verifica il segnale"), (810, "Che cosa hai scoperto?"),
]
CORPO = [
    (1, "/corpo 0.80 0.23"), (2, "Ricorda il carico"),
    (160, "/corpo 0.19 0.80"), (165, "Com'era la CPU?"), (280, "E la CPU ora?"),
    (370, "Com'era la RAM?"), (490, "E la RAM ora?"),
    (590, "/innesto off"), (600, "Com'era la CPU?"),
    (710, "/innesto on"), (720, "Com'era la CPU?"),
]


def racconta(prova):
    for riga in prova.log:
        if any(s in riga for s in ("tu> ", "adam0> ", "filo di ritorno", "corpo imposto", "innesto ")):
            print(riga)


def verifica_pid(prova):
    if f"il sistema mi ha assegnato il pid {prova.pid}." not in prova.voce:
        raise AssertionError(f"il PID pronunciato non coincide con {prova.pid}")


def discriminazione(cartella, coppie=32):
    """Stessi tempi e richieste in due mondi indistinguibili fino alla variazione."""
    passive = attive = 0
    for k in range(coppie):
        quando = 8 + k
        richiesta = ("Fai una prova", "Cambia ritmo", "Riprova")[k % 3]
        for modo in ("diretto", "replica"):
            p = esegui(cartella / f"{modo}-{k}.stato", [(1, "/ritorno " + modo), (quando, richiesta)],
                       quando + 34)
            if p.neurone("SFIDA3").sum() != 1:
                raise AssertionError("l'intervento previsto non è avvenuto")
            esito = p.neurone("VERIFICATO")
            passive += int(esito[quando-2] == (modo == "diretto"))
            attive += int(esito[-1] == (modo == "diretto"))
    return passive, attive


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--innesto", type=Path, help="aggiunge la prova del registro innestato")
    ap.add_argument("--repliche", action="store_true", help="ripete il confronto a 32 istanti diversi")
    args = ap.parse_args()
    prepara()
    with tempfile.TemporaryDirectory() as tmp:
        stato = Path(tmp) / "io.stato"
        primo = esegui(stato, DIALOGO, 1240)
        racconta(primo)
        verifica_pid(primo)
        np.testing.assert_array_equal(primo.neurone("VERIFICATO")[[699, 799, 929, 1129]], [1, 0, 0, 1])
        print("Risveglio dello stesso anello in un nuovo processo")
        secondo = esegui(stato, RISVEGLIO, 820)
        racconta(secondo)
        verifica_pid(secondo)
        if secondo.voce[1] != "ti chiami ada." or secondo.neurone("CONOSCO")[-1]:
            raise AssertionError("ricordo o cancellazione del nome falliti")
        if (f"il primo pid che ricordo e' {primo.pid}." not in secondo.voce or
                secondo.neurone("CAMBIOPID")[-1] != (primo.pid != secondo.pid)):
            raise AssertionError("confronto dei PID non coerente con i processi osservati")
        print("Una sorgente esterna inizialmente indistinguibile")
        replica = esegui(Path(tmp) / "replica.stato", REPLICA, 520)
        racconta(replica)
        np.testing.assert_array_equal(replica.neurone("VERIFICATO")[[99, 299, 499]], [1, 0, 1])
        print("Nessuna richiesta per i primi 35 s. Il filo viene ripristinato dopo la prova spontanea.")
        silenzio = esegui(Path(tmp) / "silenzio.stato", AUTONOMO, 970)
        racconta(silenzio)
        np.testing.assert_array_equal(silenzio.neurone("VERIFICATO")[[200, 499, 699]], [1, 0, 1])
        np.testing.assert_array_equal(silenzio.neurone("PROVATO")[[200, 499, 699]], [0, 1, 1])
        if silenzio.neurone("SEGUITA")[-1] or silenzio.neurone("SFIDA3").sum() != 1:
            raise AssertionError("l'esito della prova si è confuso con il segnale corrente")
        if args.repliche:
            prima, dopo = discriminazione(Path(tmp))
            if (prima, dopo) != (32, 64):
                raise AssertionError("risultato inatteso della discriminazione")
            print(f"Riconoscimento del collegamento · passivo {prima}/64 · dopo la variazione {dopo}/64")
        if args.innesto:
            print("Memoria del corpo, ablazione e riattivazione")
            corpo = esegui(Path(tmp) / "corpo.stato", CORPO, 810, circuito=args.innesto)
            racconta(corpo)
            np.testing.assert_array_equal(corpo.neurone("REGISTRATO")[[99, 599, 719]], [1, 0, 0])
    print("Prova funzionale. Le risposte sullo stato non misurano esperienza soggettiva.")


if __name__ == "__main__":
    main()
