import subprocess
import tempfile
import unittest
from pathlib import Path

import numpy as np

from experiments import exp09_graft as exp
from nucleo import donatore, ospite
from nucleo.innesto import Innesto, MLP, proiezioni


ROOT = Path(__file__).resolve().parents[1]


def piccolo(seme=42):
    rng = np.random.default_rng(seme)
    m, d = 48, 32

    def w(i, j):
        return rng.normal(0, .2, (i, j)).astype(np.float32)

    return MLP(w(d, m), w(m, d), w(m, d), np.ones(d, dtype=np.float32))


class TestInnesto(unittest.TestCase):
    def test_struttura_e_congelamento(self):
        q = piccolo()
        x = np.arange(q.d, dtype=np.float32)
        with self.assertRaises(ValueError):
            q.gate[0, 0] = 0
        with self.assertRaises(ValueError):
            q(x[:-1])
        altro = q.casuale(np.random.default_rng(42))
        self.assertEqual(q.down.shape, altro.down.shape)
        self.assertFalse(np.array_equal(q.gate, altro.gate))
        a = x / np.sqrt(np.mean(x**2) + q.eps)
        g = q.gate @ a
        atteso = q.down @ ((g / (1 + np.exp(-g))) * (q.up @ a))
        np.testing.assert_allclose(q(x), atteso, atol=1e-6)

    def test_ablazione_e_riattivazione(self):
        q = piccolo()
        ramo = Innesto.prepara(q, proiezioni(np.random.default_rng(2), q.d), False)
        a = ospite.crea(ramo)
        b = ospite.crea()
        stim = {(0, ospite.originali().nomi["CPU"]): .9}
        ramo.attivo = False
        for _ in range(5):
            a.tick(stim)
            b.tick(stim)
            for x, y in zip(a.leggi(), b.leggi()):
                np.testing.assert_array_equal(x, y)
        ramo.attivo = True
        a.tick()
        b.tick()
        # L'effetto è in H a t+1 e raggiunge S solo a t+2.
        np.testing.assert_array_equal(a.leggi(0), b.leggi(0))
        self.assertFalse(np.array_equal(a.leggi(1)[-3:], b.leggi(1)[-3:]))
        a.tick()
        b.tick()
        self.assertFalse(np.array_equal(a.leggi(0)[-3:], b.leggi(0)[-3:]))
        altro = ospite.crea(stato=a.leggi())
        ramo.attivo = False
        a.tick()
        altro.tick()
        np.testing.assert_array_equal(a.leggi(1), altro.leggi(1))

    def test_ordine_controllo_e_semi(self):
        rng = np.random.default_rng(17)
        carichi = exp.stimoli(rng, 2)
        condizioni = dict(exp.condizioni(piccolo(), 5))
        self.assertEqual(tuple(condizioni), exp.CONDIZIONI)
        for nome, ramo in condizioni.items():
            a = exp.registra(carichi, ramo)
            b = exp.registra(carichi, ramo, ordine=(1, 0))
            np.testing.assert_array_equal(a, b)
            self.assertTrue(np.isfinite(a).all())
            np.testing.assert_array_equal(np.ptp(a[::2, :, :3], axis=1), 0)
            self.assertEqual(exp.misure(carichi, a), exp.misure(carichi, b), nome)
        self.assertIs(condizioni["qwen_fisso"].circuito, condizioni["qwen_adattato"].circuito)
        self.assertIs(condizioni["casuale_fisso"].circuito, condizioni["casuale_adattato"].circuito)

    def test_interventi_contro_anello_completo(self):
        x = exp.stimoli(np.random.default_rng(42), 4, difficile=True)
        p = ospite.originali()
        i = p.nomi
        ramo = dict(exp.condizioni(piccolo(), 1))["qwen_adattato"]
        traccia = exp.registra(x, ramo)
        atteso = exp.interventi(x, traccia, ramo)
        self.assertTrue(ramo.attivo)
        evento = len(x) - exp.GIRI
        vero = x[evento, :, 0] > .5
        for nome, valore in atteso.items():
            a = ospite.crea(ramo, batch=len(vero))
            for g, carico in enumerate(x[:evento+9]):
                u = {(0, i["CPU"]): carico[:, 0], (0, i["RAM"]): carico[:, 1], (0, i["DT"]): .05}
                if g in (0, evento):
                    u.update({(0, i["F"]): 1, (0, i["EVENTO"]): .3})
                if g == evento + 1 and "_scambio_" in nome:
                    j = i[nome.split("_")[-1].upper()]
                    u[0, j] = a.leggi(0)[np.arange(len(vero)) ^ 1, j]
                ramo.attivo = not (nome == "cpu_8_pausa" and 1 <= g - evento <= 4)
                a.tick(u)
                a.tick({(0, i["CPU"]): .5, (0, i["RAM"]): .5, (0, i["DT"]): .05})
            self.assertEqual(valore, ((a.leggi(0)[:, i["MCPU"]] > 0) == vero).mean(), nome)

    def test_ospite_contro_processo_c(self):
        subprocess.run(["make", "-s", "-C", str(ROOT / "nucleo"), "adam0"], check=True)
        with tempfile.TemporaryDirectory() as t:
            p = Path(t)
            (p / "input").write_text("1 /corpo 0.8 0.4 0\n3 /evento 0.6\n15 ciao\n")
            subprocess.run(["./adam0", "--rinasci", "--stato", str(p / "stato"),
                            "--dt-simulato", "0.05", "--giri", "48", "--copione", str(p / "input")],
                           cwd=ROOT / "nucleo", stdin=subprocess.DEVNULL, capture_output=True, check=True)
            atteso = np.loadtxt(p / "stato", skiprows=1)
        i = ospite.originali().nomi
        a = ospite.crea()
        testo = ["CAR_" + c for c in "ciao"] + ["CAR_spazio", "CAR_invio"]
        for giro in range(1, 49):
            stim = {(0, i["DT"]): .05, (0, i["CPU"]): .8, (0, i["RAM"]): .4}
            if giro == 3:
                stim.update({(0, i["F"]): 1, (0, i["EVENTO"]): .6})
            if 15 <= giro < 15 + len(testo):
                stim.update({(0, i["FT"]): 1, (0, i[testo[giro - 15]]): 1})
            a.tick(stim)
            a.tick()
        np.testing.assert_allclose(a.leggi(0)[:-3], atteso, atol=1e-12, rtol=0)

    @unittest.skipUnless(donatore.ARCHIVIO.exists(), "circuito facoltativo assente")
    def test_circuito_reale_e_corruzione(self):
        q = MLP.qwen()
        self.assertEqual(q.gate.shape, (4864, 896))
        with tempfile.TemporaryDirectory() as t:
            file = Path(t) / "rotto.safetensors"
            dati = bytearray(donatore.ARCHIVIO.read_bytes())
            dati[-1] ^= 1
            file.write_bytes(dati)
            with self.assertRaisesRegex(ValueError, "SHA-256"):
                MLP.qwen(file)
