import unittest

import numpy as np

from experiments import exp11_incontro as e
from experiments.exp08_sync import comunicazione


class TestIncontro(unittest.TestCase):
    def test_ritrova_l_esperimento_08(self):
        # L'arco B → D dell'esperimento 08 rende l'accordo leggibile in A al tick 4.
        self.assertEqual(e.previsione(4, 1, (1, 3))[0], 4)
        self.assertIsNone(e.previsione(4, 1)[0])
        for peso, attese in ((0, 2), (1, 4)):
            risultati, accordo = comunicazione(peso)
            self.assertEqual(np.sum(risultati == accordo), attese)

    def test_forma_chiusa_dell_anello_semplice(self):
        for L in range(2, 8):
            for d in range(1, 2 * L + 1):
                for sonda in e.sonde_di(L):
                    self.assertEqual(e.previsione(L, d, None, sonda)[0],
                                     e.regola_senza_arco(L, d, sonda))

    def test_legge_del_periodo(self):
        for L, d, c in e.configurazioni(range(2, 7)):
            if c is not None:
                self.assertEqual(e.previsione(L, d, c)[0] is not None, d % e.periodo(L, c) == 0)

    def test_sovrascrittura_cancella_il_primo_bit(self):
        storia, _ = e.raggiungibili(3, 3)
        self.assertTrue(all(not r1 for _, r1, _ in storia))

    def test_misura_conforme_alla_previsione(self):
        rng = np.random.default_rng(7)
        for L, d, c in [(3, 1, None), (4, 1, (1, 3)), (4, 2, (0, 3)), (5, 2, (2, 0)), (6, 3, (3, 1))]:
            T_max = d + 3 * L
            sonde = e.sonde_di(L)
            for famiglia in e.FAMIGLIE:
                esiti = e.misura(L, d, c, sonde, T_max, rng, famiglia, ordine_casuale=True)
                for sonda in sonde:
                    _, possibile = e.previsione(L, d, c, sonda, T_max)
                    for T, (corrette, margine) in esiti[sonda].items():
                        self.assertEqual(corrette, 4 if possibile[T] else 2, (L, d, c, sonda, T, famiglia))
                        if famiglia == "conteggio" and possibile[T]:
                            self.assertGreaterEqual(margine, 2)

    def test_lettura_migliore(self):
        self.assertEqual(e.migliore_lettura(e.BIT[:, :1])[0], 2)
        self.assertEqual(e.migliore_lettura(e.BIT[:, :1] + 3 * e.BIT[:, 1:])[0], 4)
        self.assertEqual(e.migliore_lettura(np.zeros((4, 1)))[0], 2)


if __name__ == "__main__":
    unittest.main()
