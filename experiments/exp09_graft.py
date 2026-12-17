"""Esperimento 09 · Il trapianto aiuta a ricordare il corpo all'ultimo evento?"""
import argparse
import csv
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np

from nucleo import ospite
from nucleo.anello import periodo_coda
from nucleo.donatore import ARCHIVIO
from nucleo.innesto import Innesto, MLP, percezione, proiezioni


CONDIZIONI = ("ospite", "casuale_fisso", "qwen_fisso", "casuale_adattato", "qwen_adattato")
DISTURBI = 12
GIRI = 64


def stimoli(rng, gruppi, difficile=False):
    """Quartetti appaiati per ampiezza e disturbi. Cambiano solo i segni al primo evento."""
    segni = np.array([[1, 1], [-1, 1], [1, -1], [-1, -1]])
    carichi = np.zeros((GIRI, gruppi, 4, 2))
    intervallo = (0.02, 0.35) if difficile else (0.35, 0.96)
    limite = 1 if difficile else 0.45
    carichi[0] = rng.uniform(*intervallo, (gruppi, 1, 2)) * segni
    carichi[1:DISTURBI+1] = rng.uniform(-limite, limite, (DISTURBI, gruppi, 1, 2))
    if difficile:
        # Un evento forte precedente, uguale nei quattro membri del gruppo.
        pre = rng.uniform(-1, 1, (6, gruppi, 1, 2))
        pre[0] = np.sign(pre[0]) * .9
        carichi = np.concatenate((np.repeat(pre, 4, axis=2), carichi))
    return 0.5 + 0.5 * carichi.reshape(-1, gruppi * 4, 2)


def condizioni(qwen, seme):
    """Le due interfacce adattate vedono gli stessi 512 esempi, disgiunti dalle prove."""
    donatore, interfacce, _ = np.random.SeedSequence(seme).spawn(3)
    casuale = qwen.casuale(np.random.default_rng(donatore))
    progetto = proiezioni(np.random.default_rng(interfacce), qwen.d)
    for nome in CONDIZIONI:
        circuito = casuale if nome.startswith("casuale") else qwen
        ramo = Innesto.prepara(circuito, progetto, nome.endswith("adattato"))
        ramo.attivo = nome != "ospite"  # calcolo fittizio disconnesso a parità di budget
        yield nome, ramo


def registra(carichi, ramo, *, ordine=None):
    """Traiettoria pari stimolata e traiettoria dispari di controllo, un unico clock."""
    i = ospite.originali().nomi
    anello = ospite.crea(ramo, batch=carichi.shape[1])
    traccia = []
    for g, carico in enumerate(carichi):
        for fase in range(2):
            impulsi = {(0, i["DT"]): 0.05, (0, i["CPU"]): 0.5, (0, i["RAM"]): 0.5}
            if fase == 0:
                impulsi[0, i["CPU"]], impulsi[0, i["RAM"]] = carico.T
                if g == 0 or g == len(carichi) - GIRI:
                    impulsi[0, i["F"]] = 1
                    impulsi[0, i["EVENTO"]] = 0.3
            anello.tick(impulsi, ordine=ordine)
            s, h = anello.leggi()
            traccia.append(np.concatenate([s[:, -3:], h[:, -3:]], axis=1))
    return np.array(traccia)


def misure(carichi, traccia):
    # Dopo il secondo tick di ogni giro torna al taglio la storia dell'evento.
    z = traccia[1::2, :, :3][-GIRI:]
    c, r = (carichi[-GIRI] > 0.5).T
    vero = np.stack((c, r, c == r), axis=1)
    giusto = (z > 0) == vero
    # Coppie che differiscono solo nel segno iniziale della CPU.
    distanza = np.linalg.norm(z[:, ::2] - z[:, 1::2], axis=-1).mean(axis=1)
    coda = z[-32:]
    periodi = np.array([periodo_coda(x, 8, 1e-4) for x in coda.transpose(1, 0, 2)])
    if not np.isfinite(traccia).all():
        raise ValueError("attivazioni non finite")
    return {
        "carichi_0": giusto[0, :, :2].mean(),
        "carichi_8": giusto[8, :, :2].mean(),
        "accordo_8": giusto[8, :, 2].mean(),
        "carichi_63": giusto[-1, :, :2].mean(),
        "accordo_63": giusto[-1, :, 2].mean(),
        "distanza_0": distanza[0],
        "distanza_8": distanza[8],
        "distanza_63": distanza[-1],
        "picco": np.abs(z).max(),
        "rms": np.sqrt(np.mean(z**2)),
        "variazione_coda": np.mean(np.abs(np.diff(coda, axis=0))),
        "fissi": np.mean(periodi == 1),
        "cicli_2_8": np.mean(periodi > 1),
        "indeterminati": np.mean(periodi == 0),
    }


def interventi(carichi, traccia, ramo):
    """Riparte dallo stesso registro appena scritto e modifica una sola cosa.

    Fra eventi il registro dipende solo da z e dai carichi. Si verifica questa
    riduzione contro la rete completa prima di usarla per i controfattuali.
    """
    z = traccia[1::2, :, :3][-GIRI:]
    carichi = carichi[-GIRI:]
    atteso = carichi[0, :, 0] > .5
    compagno = np.arange(len(atteso)) ^ 1  # stessa RAM, segno CPU opposto
    disconnesso = replace(ramo, attivo=False)

    def prova(scambia=None, sospendi=False):
        x = z[0].copy()
        if scambia is not None:
            x[:, scambia] = x[compagno, scambia]
        for g in range(1, 9):
            circuito = disconnesso if sospendi and g <= 4 else ramo
            x = percezione(*carichi[g].T, 0, x, circuito)
            if scambia is None and not sospendi:
                np.testing.assert_array_equal(x, z[g])
        return np.mean((x[:, 0] > 0) == atteso)

    return {"cpu_8": prova(), "cpu_8_pausa": prova(sospendi=True),
            "cpu_8_scambio_mcpu": prova(0), "cpu_8_scambio_mram": prova(1)}


def esperimento(qwen, semi, gruppi, cartella=None, difficile=False):
    if cartella:
        cartella.mkdir(parents=True, exist_ok=True)
    for seme in range(semi):
        rng = np.random.default_rng(np.random.SeedSequence(seme).spawn(3)[2])
        carichi = stimoli(rng, gruppi, difficile)
        for nome, ramo in condizioni(qwen, seme):
            traccia = registra(carichi, ramo)
            if cartella:
                np.savez_compressed(cartella / f"{seme:02d}-{nome}.npz", carichi=carichi, SH=traccia)
            yield {"seme": seme, "condizione": nome, "difficile": difficile,
                   **misure(carichi, traccia), **interventi(carichi, traccia, ramo)}


def riepilogo(righe):
    print("Medie per seme. C e R sono i segni di CPU e RAM, A la loro concordanza.")
    print("condizione         CR@0   CR@8    A@8  CR@63   A@63    Δ@8   fissi   cicli")
    for nome in CONDIZIONI:
        valori = [r for r in righe if r["condizione"] == nome]
        chiavi = ["carichi_0", "carichi_8", "accordo_8", "carichi_63", "accordo_63",
                  "distanza_8", "fissi", "cicli_2_8"]
        print(f"{nome:17s}" + "".join(f"{np.mean([r[k] for r in valori]):7.3f}" for k in chiavi))
    for tipo in ("fisso", "adattato"):
        for metrica in ("carichi_8", "accordo_8"):
            def serie(donatore):
                return np.array([r[metrica] for r in righe if r["condizione"] == f"{donatore}_{tipo}"])
            delta = serie("qwen") - serie("casuale")
            print(f"Qwen − casuale · {tipo} · {metrica} · media {delta.mean():+.4f} "
                  f"· intervallo tra semi [{delta.min():+.4f}, {delta.max():+.4f}]")
    print("Sola CPU a 8 giri · riferimento, sospensione 1–4, scambio MCPU o MRAM")
    for nome in CONDIZIONI:
        valori = [r for r in righe if r["condizione"] == nome]
        print(f"{nome:17s}" + "".join(f"{np.mean([r[k] for r in valori]):7.3f}" for k in
              ("cpu_8", "cpu_8_pausa", "cpu_8_scambio_mcpu", "cpu_8_scambio_mram")))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--semi", type=int, default=8)
    ap.add_argument("--gruppi", type=int, default=16, help="quartetti per seme")
    ap.add_argument("--tracce", type=Path)
    ap.add_argument("--csv", type=Path)
    ap.add_argument("--difficile", action="store_true", help="sostituzione di un ricordo forte con uno debole")
    args = ap.parse_args()
    if args.semi < 1 or args.gruppi < 1:
        ap.error("servono almeno un seme e un quartetto")
    if not ARCHIVIO.exists():
        ap.error("manca il blocco Qwen, esegui prima make donatore")
    risultati = []
    for riga in esperimento(MLP.qwen(), args.semi, args.gruppi, args.tracce, args.difficile):
        risultati.append(riga)
        print(f"seme {riga['seme']} · {riga['condizione']}", file=sys.stderr, flush=True)
    if args.csv:
        args.csv.parent.mkdir(parents=True, exist_ok=True)
        with args.csv.open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=risultati[0].keys(), lineterminator="\n")
            w.writeheader()
            w.writerows(risultati)
    riepilogo(risultati)


if __name__ == "__main__":
    main()
