"""Il banco web usa gli stessi stati e le stesse transizioni delle prove da terminale."""
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from experiments import exp09_graft as exp9, exp10_self as exp10
from nucleo import ospite
from nucleo.donatore import ARCHIVIO
from webapp import laboratorio as lab


def turno(testo, precedente=None, **opzioni):
    richiesta = dict(cpu=.8, ram=.23, text=testo, **opzioni)
    if precedente:
        richiesta.update(state=precedente["state"], replay=precedente["replay"])
    return json.loads(json.dumps(lab.dialogo(richiesta), allow_nan=False))


class TestLaboratorio(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        exp10.prepara()

    def test_incontro(self):
        r = json.loads(json.dumps(lab.incontro({"L": 4, "d": 1, "link": [1, 3], "family": "tanh"})))
        self.assertEqual((r["first"], r["period"]), (4, 1))
        self.assertTrue(all(x["correct"] == (4 if x["possible"] else 2) for x in r["rows"]))
        for errato in ({"L": 9}, {"L": 4, "link": [0, 1]}, {"L": 4, "probe": 0}, {"family": "x"}):
            with self.assertRaises(ValueError):
                lab.incontro(errato)

    def test_tick_con_due_impulsi(self):
        for inverso in (False, True):
            stato = lab.sincrono(dict(pulses=[1, None, None, None], reverse=inverso))
            self.assertEqual(stato["state"], [0, 1, 0, 0])
            stato = lab.sincrono(dict(**stato, reverse=inverso, pulses=[None, None, -1, None]))
            self.assertEqual(stato["state"], [0, 0, 1, -1])
            self.assertEqual(lab.sincrono(stato)["state"], [-1, 0, 0, 1])

    def test_tabella_anche_senza_pesi(self):
        with patch.object(lab, "ARCHIVIO", Path("nessun-archivio")):
            dati = lab.informazioni({"exp": "09"})
        self.assertFalse(dati["available"])
        campioni = {(r["difficile"], r["condizione"], int(r["seme"])) for r in dati["rows"]}
        self.assertEqual(campioni, {(d, c, k) for d in ("True", "False")
                                    for c in exp9.CONDIZIONI for k in range(8)})
        self.assertEqual(lab.informazioni({"exp": "10"})["n"], len(ospite.dialogo().nascita))

    def test_continuita_degli_stimoli(self):
        for condizione in exp9.CONDIZIONI if ARCHIVIO.exists() else ("ospite",):
            dati = dict(cpu=.8, ram=.23, condition=condizione, event=True)
            inizio = lab.trapianto(dati)
            resto = lab.trapianto({**dati, "event": False, "state": inizio["state"], "steps": 8})
            atteso = exp9.registra(np.tile([.8, .23], (9, 1, 1)), lab._innesto(condizione))
            np.testing.assert_allclose(inizio["z"] + resto["z"], atteso[1::2, 0, :3], atol=1e-6)
            self.assertEqual(resto, lab.trapianto({**dati, "event": False,
                                                   "state": inizio["state"], "steps": 8}))

    def test_stato_isolato_e_pid_del_server(self):
        prima = turno("Mi chiamo Ada")
        altra = turno("Come mi chiamo?")
        self.assertEqual(prima["phrases"], ["piacere, ada."])
        self.assertIn("non conosco", altra["phrases"][0])
        self.assertEqual(turno("E io?", prima)["phrases"], ["ti chiami ada."])
        self.assertIn(f"pid {os.getpid()}.", turno("Qual è il tuo PID?", prima)["phrases"][0])
        self.assertFalse(turno("Dimentica il mio nome", prima)["probe"]["CONOSCO"])

    def test_il_confronto_dei_pid_non_dipende_dal_segnale_di_riavvio(self):
        # La pagina non scrive mai RIPRESO. Si interviene solo sul sensore PID.
        with patch.object(lab.os, "getpid", return_value=1900):
            iniziale = turno("Sei lo stesso processo?")
            self.assertIn("coincide", iniziale["phrases"][0])
        for altro in (19, 1901, 19000):
            with patch.object(lab.os, "getpid", return_value=altro):
                cambiato = turno("Il tuo PID è cambiato?", iniziale)
                self.assertIn("altro processo", cambiato["phrases"][0])
                self.assertIn("1900.", turno("Qual era il primo PID?", cambiato)["phrases"][0])
                self.assertIn(f"pid {altro}.", turno("Qual è il tuo PID?", cambiato)["phrases"][0])

    def test_ritorno_contro_processo_c(self):
        r = turno("Verifica il segnale", wire="replica")
        self.assertEqual(r["probe"]["VERIFICATO"], 1)
        s = turno("", r, wire="replica", quiet=True)
        self.assertEqual(s["probe"]["PROVATO"], 1)
        self.assertEqual(s["probe"]["SEGUITA"], 0)
        self.assertEqual(s["probe"]["VERIFICATO"], 0)
        fine = turno("Che cosa hai scoperto?", s, wire="diretto")
        self.assertEqual(fine["probe"]["VERIFICATO"], 1)
        cambio = r["steps"] + s["steps"] + 1
        eventi = [(1, "/corpo 0.80 0.23"), (1, "/ritorno replica"), (1, "Verifica il segnale"),
                  (cambio, "/ritorno diretto"), (cambio, "Che cosa hai scoperto?")]
        with tempfile.TemporaryDirectory() as d:
            p = exp10.esegui(Path(d) / "confronto", eventi, cambio + fine["steps"] - 1)
        self.assertEqual(r["phrases"] + s["phrases"] + fine["phrases"], p.voce)
        for k, v in fine["probe"].items():
            self.assertAlmostEqual(p.neurone(k)[-1], v, places=6, msg=k)

    def test_ingressi_errati(self):
        with self.assertRaises(ValueError):
            lab.sincrono(dict(state=[0, 0, np.nan, 0]))
        with self.assertRaises(ValueError):
            lab.trapianto(dict(cpu=.7, ram=.4, condition="ospite", steps=33))
        with self.assertRaises(ValueError):
            lab.dialogo(dict(cpu=1, ram=.3, state=[[(-1, .2)], []]))
        for argomenti in (dict(wire="ignoto"), dict(replay=2)):
            with self.assertRaises(ValueError):
                turno("ciao", **argomenti)
        with self.assertRaises(ValueError):
            turno("x" * 161)

    @unittest.skipUnless(ARCHIVIO.exists(), "circuito facoltativo assente")
    def test_scollegamento_durante_il_dialogo(self):
        r = turno("Ricorda il carico", graft=True)
        self.assertEqual(r["probe"]["REGISTRATO"], 1)
        s = lab.dialogo(dict(cpu=.19, ram=.8, text="Com'era la CPU?", state=r["state"], graft=True))
        self.assertIn("sopra la meta", s["phrases"][0])
        t = turno("Com'era la CPU?", s, graft=False)
        self.assertIn("scollegato", t["phrases"][0])
        self.assertIn("non ho un campione", turno("Com'era la CPU?", t, graft=True)["phrases"][0])
