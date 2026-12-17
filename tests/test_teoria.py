"""Controesempi e controlli di docs/critica-reti-chiuse.md."""
import unittest

import numpy as np

from experiments import exp01_loop_232 as e1
from experiments import exp02_strict_chaotic as e2
from experiments.exp09_graft import GIRI, stimoli
from nucleo.anello import Anello, Denso, giro_sequenziale, periodo_coda


def lineare(W):
    return Denso(np.array(W, float), np.zeros(len(W)), None)


class TestTeoria(unittest.TestCase):
    def test_due_ciclo_incompatibile_con_la_chiusura_stretta(self):
        a = .5
        k = np.arctanh(a) / np.tanh(a)
        w1 = np.array([[1., 0.], [0., 1.], [1., 1.]])
        w2 = np.array([[-k, 0., 2.], [0., -k, 2.]])
        theta = e1.pack(w1, np.zeros(3), w2, np.zeros(2))
        x = np.array([a, -a])
        y, _, _ = e1.run_loop(theta, x, e1.I2, 100)
        np.testing.assert_allclose(y, np.tile([-x, x], (50, 1)), atol=1e-14, rtol=0)
        # L'incrociata dovrebbe dare due uscite diverse sullo stesso ingresso.
        np.testing.assert_allclose(e1.S @ y[0], x, atol=1e-14, rtol=0)
        self.assertFalse(np.allclose(y[0], y[1]))
        # La direzione (1, 1) si espande pur restando l'orbita di periodo 2.
        autovalore = (1 - a*a) * (4 - k * (1 - np.tanh(a)**2))
        self.assertAlmostEqual(e2.lyapunov(theta, x), np.log(autovalore), delta=2e-4)
        self.assertGreater(np.log(autovalore), .02)

    def test_sovrascrivere_un_taglio_non_azzera_tutte_le_fasi(self):
        coppia = [lineare([[1]]), lineare([[1]])]
        a = Anello(coppia, [[7], [1]])
        b = Anello(coppia, [[7], [-1]])
        a.tick({(0, 0): 0})
        b.tick({(0, 0): 0})
        self.assertEqual((a.leggi(0)[0], b.leggi(0)[0]), (1, -1))
        a.tick()
        b.tick()
        self.assertEqual((a.leggi(0)[0], b.leggi(0)[0]), (0, 0))
        self.assertEqual((a.leggi(1)[0], b.leggi(1)[0]), (1, -1))
        for anello in (a, b):
            anello.tick({(0, 0): 0, (1, 0): 0})
        np.testing.assert_array_equal(a.leggi(), b.leggi())

    def test_stessa_maschera_memorie_opposte(self):
        # Scrivo x e leggo y. In entrambe le configurazioni μ = 1/2.
        for peso, atteso in ((0, 0), (1, 1)):
            a = Anello([lineare([[0, 0], [1, peso]])])
            a.tick({(0, 0): 1})
            a.tick({(0, 0): 0})
            self.assertEqual(a.leggi(0)[1], atteso)

    def test_cambiare_taglio_puo_perdere_informazione(self):
        g = lineare([[1], [0]])
        f = lineare([[1, 0]])
        x, y = np.array([3., 1.]), np.array([3., -1.])
        self.assertFalse(np.array_equal(x, y))
        np.testing.assert_array_equal(giro_sequenziale([g, f], x), giro_sequenziale([g, f], y))
        np.testing.assert_array_equal(giro_sequenziale([g, f], x[:1], 1), [3])

    def test_una_sonda_puo_nascondere_un_ciclo(self):
        a = Anello([lineare([[1, 0], [0, -1]])], [[1, 1]])
        traccia = []
        for _ in range(16):
            a.tick()
            traccia.append(a.leggi(0))
        self.assertEqual(periodo_coda(np.array(traccia)[:, 0]), 1)
        self.assertEqual(periodo_coda(traccia), 2)

    def test_semigruppo_non_invertibile(self):
        def phi(x, dt):
            return np.maximum(0, x - dt)
        x = np.arange(21) / 4
        np.testing.assert_equal(phi(phi(x, .25), .75), phi(x, 1))
        self.assertEqual(phi(0, 1), phi(.5, 1))

    def test_due_bit_sono_sufficienti_per_il_compito_del_corpo(self):
        # Controllo logico fuori budget, con specifica nota. Nessun MLP.
        for difficile in (False, True):
            for seme in range(8):
                rng = np.random.default_rng(np.random.SeedSequence(seme).spawn(3)[2])
                x = stimoli(rng, 16, difficile)
                memoria = np.zeros(x.shape[1:], dtype=bool)
                for t, carichi in enumerate(x):
                    if t in (0, len(x) - GIRI):
                        memoria[:] = carichi > .5
                verita = x[-GIRI] > .5
                np.testing.assert_equal(memoria, verita)
                np.testing.assert_equal(memoria[:, 0] == memoria[:, 1], verita[:, 0] == verita[:, 1])
