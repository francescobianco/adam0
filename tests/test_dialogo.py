import tempfile
import unittest
from pathlib import Path

import numpy as np

from experiments import exp10_self as exp
from nucleo import genera_pesi as g
from nucleo.donatore import ARCHIVIO
from nucleo.esporta import esporta
from nucleo.genera_io import Io
from nucleo.innesto import Innesto, MLP, percezione, proiezioni


class TestDialogo(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        exp.prepara()

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.stato = Path(tmp.name) / "prova.stato"

    def test_perimetro_e_file_originale(self):
        g.scrivi(self.stato)
        self.assertEqual(self.stato.read_bytes(), (exp.NUCLEO / "pesi" / "adam0.pesi").read_bytes())
        nomi = [k for k, _ in g.stato(Io())]
        nascosti = [u[1] for u in g.costruisci(Io())[0]]
        for etichette, limite in ((nomi, 32), (nascosti, 48)):
            self.assertEqual(len(set(etichette)), len(etichette))
            self.assertLess(max(len(k.encode()) for k in etichette), limite)

    def test_dialogo_risveglio_e_cancellazione(self):
        prima = exp.esegui(self.stato, exp.DIALOGO, 1240)
        exp.verifica_pid(prima)
        self.assertIn("software", prima.voce[0])
        self.assertIn("nucleo cognitivo", prima.voce[0])
        self.assertEqual(prima.voce[1:3], ["piacere, ada.", "ti chiami ada."])
        self.assertIn("non posso stabilire", prima.voce[4])
        self.assertEqual(prima.voce[5:], [
            "il segnale che emetto torna come previsto.",
            "ho perso il riscontro del mio segnale.",
            "il ritorno non coincide con la mia previsione.",
            "il ritorno non coincide con la mia previsione.",
            "il mio segnale e' tornato coerente.",
            "il segnale che emetto torna come previsto.",
        ])
        self.assertTrue(np.all(prima.neurone("VERIFICATO")[727:1039] == 0))
        self.assertTrue(np.all(prima.neurone("VERIFICATO")[1050:] == 1))
        self.assertEqual(prima.neurone("CONOSCO", "I").max(), 0)
        self.assertEqual(prima.neurone("CONOSCO")[-1], 1)
        dopo = exp.esegui(self.stato, exp.RISVEGLIO, 820)
        exp.verifica_pid(dopo)
        self.assertIn("ripreso", dopo.voce[0])
        self.assertEqual(dopo.voce[1], "ti chiami ada.")
        self.assertEqual(dopo.neurone("CONOSCO")[-1], 0)
        self.assertIn("non conosco", dopo.voce[4])
        self.assertEqual(dopo.voce[5], f"il primo pid che ricordo e' {prima.pid}.")
        self.assertIn("altro processo" if prima.pid != dopo.pid else "coincide", dopo.voce[6])
        self.assertEqual(dopo.neurone("CAMBIOPID")[-1], int(prima.pid != dopo.pid))
        # La cancellazione rimuove anche i bit del registro latente.
        lettere = [r for r in self.stato.read_text().splitlines() if " # N_" in r]
        self.assertEqual(len(lettere), 26 * Io.lmax)
        self.assertTrue(all(r.startswith("0 #") for r in lettere))

    def test_risposte_in_coda_e_nomi_nuovi(self):
        parole = ["Chi sei?", "Perché?", "Come mi chiamo?", "Francesco", "chi sono io?",
                  "ripeti", "mi chiamo abcdefghijklmnopq", "come mi chiamo?", "il mio nome è Lia",
                  "comE mi CHIAMO?", "banana", "banana"]
        r = exp.esegui(self.stato, enumerate(parole, 1), 985)
        exp.verifica_pid(r)
        self.assertIn("non conosco", r.voce[2])
        self.assertEqual(r.voce[3:6], ["piacere, francesco.", "ti chiami francesco.", "ti chiami francesco."])
        self.assertIn("sedici lettere", r.voce[6])
        self.assertEqual(r.voce[7:12], ["ti chiami francesco.", "piacere, lia.", "ti chiami lia.",
                                      "non capisco: banana?", "me l'hai detto prima."])

    def test_ricordo_non_dedotto_dalla_domanda(self):
        for nome in ["alessandro", "beatrice", "ilariamonica", "abcdefghijklmnop"]:
            r = exp.esegui(self.stato, [(1, "Chiamami " + nome), (2, "Chi sono?")], 180)
            self.assertEqual(r.voce[:2], [f"piacere, {nome}.", f"ti chiami {nome}."])

    def test_sincrono_invariante_al_riavvio(self):
        eventi = [(2, "ciao"), (17, "/evento 0.6"), (23, "come stai")]
        pesi = exp.NUCLEO / "pesi" / "adam0.pesi"
        intera = exp.esegui(self.stato, eventi, 240, pesi=pesi)
        spezzata = self.stato.with_suffix(".due")
        a = exp.esegui(spezzata, eventi, 90, pesi=pesi)
        b = exp.esegui(spezzata, [], 150, pesi=pesi)
        self.assertEqual(self.stato.read_bytes(), spezzata.read_bytes())
        for fase in ("S", "I", "T"):
            ricucita = np.vstack([a.tracce[fase], b.tracce[fase]])
            np.testing.assert_array_equal(intera.tracce[fase][:, 2:], ricucita[:, 2:])
        classica = exp.esegui(self.stato.with_suffix(".uno"), eventi, 240, pesi=pesi, sincrono=False)
        np.testing.assert_array_equal(intera.tracce["T"], classica.tracce["T"])

    def test_non_sovrascrive_stato_incompatibile_o_troncato(self):
        pesi = exp.NUCLEO / "pesi" / "adam0.pesi"
        exp.esegui(self.stato, [], 5, pesi=pesi, sincrono=False)
        classico = self.stato.read_bytes()
        with self.assertRaisesRegex(RuntimeError, "incompatibile"):
            exp.esegui(self.stato, [], 5, pesi=pesi)
        self.assertEqual(self.stato.read_bytes(), classico)
        self.stato.write_bytes(b"ADAM0-STATO 2 869 2091\n0\n")
        incompleto = self.stato.read_bytes()
        with self.assertRaisesRegex(RuntimeError, "incompleto"):
            exp.esegui(self.stato, [], 5, pesi=pesi)
        self.assertEqual(self.stato.read_bytes(), incompleto)

    def test_cache_invalida_blocca_la_nascita(self):
        cache = self.stato.with_suffix(".bin")
        cache.write_bytes(b"ADAM0-I1")
        with self.assertRaisesRegex(RuntimeError, "innesto mancante o incompatibile"):
            exp.esegui(self.stato, [], 5, circuito=cache)
        self.assertFalse(self.stato.exists())

    def test_senza_donatore(self):
        r = exp.esegui(self.stato, [(1, "ricorda il carico"), (120, "com'era la cpu?")], 240)
        self.assertEqual(r.voce, ["il circuito di memoria del corpo e' scollegato."] * 2)

    def test_replica_inganna_il_confronto_passivo(self):
        self.assertEqual(exp.discriminazione(self.stato.parent, coppie=6), (6, 12))
        r = exp.esegui(self.stato, exp.REPLICA, 520)
        self.assertIn("torna come previsto", r.voce[0])
        self.assertIn("non ha seguito", r.voce[2])
        self.assertIn("ritorno ha seguito", r.voce[-1])

    def test_iniziativa_e_ricordo_della_prova(self):
        r = exp.esegui(self.stato, exp.AUTONOMO, 970)
        self.assertEqual(r.neurone("FT")[:699].sum(), 0)
        self.assertEqual(r.neurone("SFIDA3").sum(), 1)
        self.assertIn("non ha seguito", r.voce[1])
        self.assertIn("torna come previsto", r.voce[-2])
        self.assertIn("ultima prova il ritorno non ha seguito", r.voce[-1])
        # La risposta sull'esito sopravvive anche al riavvio e viene sostituita.
        domanda = [(1, "Come è andata?"), (150, "Riprova"), (300, "Esito?")]
        dopo = exp.esegui(self.stato, domanda, 440)
        self.assertEqual(dopo.voce[0], r.voce[-1])
        self.assertIn("ultima prova il ritorno ha seguito", dopo.voce[-1])
        self.assertEqual(dopo.neurone("SEGUITA")[-1], 1)

    def test_attende_quiete_e_coerenza(self):
        for dt in (.1, .05, .03125):
            p = exp.esegui(self.stato.with_suffix(f".{dt}"), [], int(25/dt), dt=dt)
            giri, = np.flatnonzero(p.neurone("SFIDA1")) + 1
            self.assertTrue(15 < giri * dt <= 15 + 3*dt)
            self.assertEqual(p.neurone("SEGUITA")[-1], 1)
        for filo in ("muto", "invertito"):
            p = exp.esegui(self.stato.with_suffix("." + filo),
                           [(1, "/ritorno " + filo), (410, "Riprova")], 550)
            self.assertEqual(p.neurone("PROVATO").sum(), 0)
            self.assertIn("non coincide", p.voce[-1])

    @unittest.skipUnless(ARCHIVIO.exists(), "circuito facoltativo assente")
    def test_innesto_c_contro_numpy_e_ablazione(self):
        cache = self.stato.with_suffix(".bin")
        esporta(cache)
        r = exp.esegui(self.stato, exp.CORPO, 810, circuito=cache)
        self.assertIn("inviato il carico", r.voce[0])
        self.assertEqual(r.voce[1:], [
            "secondo il mio registro la cpu era sopra la meta'.",
            "la cpu e' al massimo a meta' carico.",
            "secondo il mio registro la ram non superava la meta'.",
            "piu' di meta' della ram e' occupata.",
            "il circuito di memoria del corpo e' scollegato.",
            "non ho un campione da ricordare.",
        ])
        q = MLP.qwen()
        rng = np.random.default_rng(np.random.SeedSequence(0).spawn(3)[1])
        ramo = Innesto.prepara(q, proiezioni(rng, q.d), True)
        # Ogni singola transizione parte dalla fotografia effettivamente vista dal C.
        def s(k):
            return r.neurone(k, "S")
        nomi = ("MCPU", "MRAM", "MACCORDO")
        z = np.stack([s(k) for k in nomi], axis=1)
        riferimento = []
        for start in range(0, len(z), 64):
            sl = slice(start, start + 64)
            x = (s("CPU")[sl], s("RAM")[sl], np.maximum(s("F"), s("CAMPIONE"))[sl], z[sl])
            riferimento.append(np.where(s("INNESTO")[sl, None], percezione(*x, ramo), percezione(*x, None)))
        nativo = np.stack([r.neurone(k) for k in nomi], axis=1)
        np.testing.assert_allclose(nativo, np.vstack(riferimento), atol=1e-5, rtol=1e-5)
        np.testing.assert_array_equal(r.neurone("REGISTRATO")[[99, 589, 719]], [1, 0, 0])
