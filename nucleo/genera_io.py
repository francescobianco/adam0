"""Esperimento 10. Profilo alternativo del generatore di pesi del processo C.

Le frasi sono progettate, la scelta dipende dai neuroni. Il processo vede lettere e
segnali elettrici. Non contiene un interprete italiano, un secondo dialogante o una
tabella di risposte. Anche il nome dell'interlocutore vive nello stato dell'anello.
"""
from pathlib import Path

from . import genera_pesi as g


VARIANTI = {
    "stai_alto": "sto eseguendo un compito.",
    "stai_medio": "sono in ascolto.",
    "stai_basso": "sto girando a riposo.",
    "annoio": "posso fare una prova del mio segnale?",
    "fatica": "la cpu e' sotto sforzo.",
    "mac_alto": "il carico della macchina e' alto.",
}
FRASI = [(k, VARIANTI.get(k, t)) for k, t in g.FRASI] + [
    ("io", "sono adam0, un software. il mio nucleo cognitivo gira in un anello."),
    ("io_chiedo", "sono adam0, un software. il mio nucleo cognitivo gira in un anello. tu come ti chiami?"),
    ("io_incerto", "sono adam0, un software. non riesco a verificare il ritorno del mio segnale."),
    ("pid", "il sistema mi ha assegnato il pid "),
    ("primo_pid", "il primo pid che ricordo e' "),
    ("senza_pid", "non leggo un pid dal sistema."),
    ("pid_uguale", "il mio pid coincide con il primo che ricordo."),
    ("pid_diverso", "il pid e' cambiato. la mia memoria e' passata a un altro processo."),
    ("dove", "giro in un processo su questa macchina."),
    ("limite", "sono un software. posso descrivere il mio stato. non posso stabilire se provo qualcosa."),
    ("nucleo", "a ogni tick i miei strati leggono lo stato precedente. ricordo qualcosa tra un giro e il successivo."),
    ("prova_si", "il segnale che emetto torna come previsto."),
    ("prova_no", "il ritorno non coincide con la mia previsione."),
    ("spiega", "confronto il ritorno con il bit che ho emesso. dopo un errore devo verificarlo di nuovo."),
    ("segue", "ho cambiato il ritmo. il ritorno ha seguito la variazione."),
    ("non_segue", "ho cambiato il ritmo. il ritorno non ha seguito la variazione."),
    ("mai_provato", "non ho ancora cambiato il ritmo. vuoi che faccia una prova?"),
    ("esito_si", "all'ultima prova il ritorno ha seguito il mio cambio di ritmo."),
    ("esito_no", "all'ultima prova il ritorno non ha seguito il mio cambio di ritmo."),
    ("perso", "ho perso il riscontro del mio segnale."),
    ("ritrovato", "il mio segnale e' tornato coerente."),
    ("istruzioni", "posso dirti chi sono, ricordare il tuo nome e controllare il mio segnale. vuoi provare?"),
    ("prima_volta", "questo processo e' partito senza una memoria salvata."),
    ("risveglio", "ho ripreso lo stato salvato prima di dormire."),
    ("chiedi", "non conosco il tuo nome. come ti chiami?"),
    ("presenta", "piacere, "),
    ("utente", "ti chiami "),
    ("nome_lungo", "posso ricordare un solo nome di al massimo sedici lettere. come ti chiami?"),
    ("mem_vuota", "non ho registrato un nome o un campione del corpo."),
    ("mem_corpo", "ho un ricordo del carico della macchina."),
    ("nessuna_frase", "non ho una frase da ripetere."),
    ("dimenticato", "ho cancellato il nome dalla mia memoria."),
    ("va_bene", "va bene. possiamo parlare senza un nome."),
    ("punto", "."),
    ("sensori_veri", "leggo il carico della macchina dal sistema."),
    ("sensori_finti", "i valori del corpo sono simulati."),
    ("sensori_spenti", "i sensori della macchina sono disattivati."),
    ("cpu_su", "la cpu supera la meta' del carico."),
    ("cpu_giu", "la cpu e' al massimo a meta' carico."),
    ("ram_su", "piu' di meta' della ram e' occupata."),
    ("ram_giu", "al massimo meta' della ram e' occupata."),
    ("registrato", "ho inviato il carico al mio registro. chiedimi com'era la cpu o la ram."),
    ("niente", "non ho un campione da ricordare."),
    ("senza", "il circuito di memoria del corpo e' scollegato."),
    ("con", "ho un circuito innestato per ricordare il carico della macchina."),
    ("cpu_prima_su", "secondo il mio registro la cpu era sopra la meta'."),
    ("cpu_prima_giu", "secondo il mio registro la cpu non superava la meta'."),
    ("ram_prima_su", "secondo il mio registro la ram era sopra la meta'."),
    ("ram_prima_giu", "secondo il mio registro la ram non superava la meta'."),
    ("debole", "il mio ricordo del carico e' troppo debole per rispondere."),
    ("contesto", "su cosa? prova a chiedermi del segnale, della cpu o della ram."),
]

# Alternative in ordine di priorità. Ogni stringa è una congiunzione di parole
# intere o di segnali dello stato (@). Le regole si valutano solo all'invio.
INTENTI = {
    "cancella": ["dimentica nome", "cancella nome", "dimenticami"],
    "rifiuta": ["@ATTESANOME no", "@ATTESANOME non voglio", "non mi chiamo"],
    "lungo": ["@MULTIPLO", "@OFFERTA @TROPPO", "@ATTESANOME @TROPPO @SINGOLA"],
    "salva": ["@OFFERTA"],
    "ripeti_frase": ["ripeti", "hai detto", "hai risposto"],
    "limite": ["cosciente", "coscienza", "senziente", "sensiente", "senzienza",
               "sentimenti", "emozioni", "provi", "consapevole", "senti dolore", "vivo"],
    "utente": ["come mi chiamo", "mio nome", "chi sono", "e io", "ricordi me", "chi io",
               "con chi parli", "con chi parlando", "mi conosci", "sai di me", "mi riconosci"],
    "cambio": ["stesso processo", "altro processo", "nuovo processo", "pid cambiato",
               "pid uguale", "pid diverso", "cambiato processo", "stesso pid"],
    "origine": ["primo pid", "pid iniziale", "pid nascita", "pid precedente", "pid prima"],
    "pid": ["pid", "tuo processo", "identificativo", "perche @T_io", "sai come software",
            "fai come software", "come sai @T_io"],
    "dove": ["dove sei", "dove giri", "qui sei", "dove vivi"],
    "spiega": ["come verifichi", "come controlli", "come fai", "come sai", "perche @T_prova"],
    "esito": ["esito", "ultima prova", "cosa scoperto", "hai scoperto", "come andata", "hai fatto"],
    "sfida": ["cambia ritmo", "fai prova", "metti prova", "riprova", "si @INVITO"],
    "prova": ["verifica", "ritorno", "segnale", "riconosci te", "riconoscerti", "riconosci ti", "prova"],
    "ripresa": ["risvegliato", "dormito", "risveglio", "dormivi"],
    "innesto": ["innesto", "trapianto", "qwen", "innestato"],
    "prima_cpu": ["cpu era", "cpu prima", "cpu ricordi"],
    "prima_ram": ["ram era", "ram prima", "ram ricordi"],
    "registra": ["ricorda corpo", "ricorda carico", "memorizza carico", "ricorda cpu",
                 "ricorda ram", "registra carico"],
    "sensori": ["sensori", "simulati", "corpo", "simulato", "cosa senti"],
    "cpu": ["cpu", "processore"],
    "ram": ["ram"],
    "ricordi": ["ricordi", "hai memoria", "memoria tua", "ricordare cosa"],
    "istruzioni": ["sai fare", "puoi fare", "interloquire", "parlare", "parli", "aiuto"],
    "nucleo": ["nucleo", "funzioni", "funziona", "pensi", "anello"],
    "stai": ["stai", "come senti"],
    "io": ["chi sei", "cosa sei", "come chiami", "tuo nome", "software", "umano", "persona",
           "programma", "e tu", "identita", "chi", "tu @SINGOLA", "nome @SINGOLA"],
    "macchina": ["macchina"],
    "zitto": ["zitto"],
    "prego": ["grazie"],
    "ciao": ["ciao", "salve", "buongiorno"],
    "ora": ["ora", "adesso", "perche"],
    "chiedi": ["mi chiamo", "chiamami"],
    "libero": ["@ATTESANOME @SINGOLA"],
    "ripeti": ["@UGUALE"],
    "ignoto": ["@PAROLA"],
}
PAROLE = sorted({w for casi in INTENTI.values() for caso in casi for w in caso.split()
                 if not w.startswith("@")})
TEMI = ("prova", "cpu", "ram", "sensori", "utente", "io", "innesto")
CIFRE = "0123456789"
RIPETIBILI = [k for k, _ in FRASI if k not in ("noncapisco", "punto", "nessuna_frase")]


class Io:
    frasi = FRASI
    lmax = 16

    def stato(self):
        continui = ["RITORNO", "RIPRESO", "SIMULATO", "SENSORI", "INNESTO"]
        continui += [f"PID_{p}_{c}" for p in range(10) for c in CIFRE]
        uscite = ["SONDA", "TURNO", "VERIFICATO"] + [g.voce(c) for c in CIFRE[1:]]
        latenti = ["ERRORE", "CONFERME", "ATTESANOME", "CONOSCO", "PRENOME", "OFFERTA",
                   "TROPPO", "OLTRE", "QUANTE", "SCRIVI", "CAMPIONE", "REGISTRATO",
                   "MCPU", "MRAM", "MACCORDO", "ALTA_CPU", "ALTA_RAM",
                   "PROCESSO", "PERSO", "MULTIPLO", "INVITO"]
        latenti += ["Q_" + w for w in PAROLE] + ["T_" + t for t in TEMI]
        latenti += [p + k for p in ("D_", "R_") for k in INTENTI]
        latenti += [f"N_{p}_{c}" for p in range(self.lmax) for c in g.LETTERE]
        latenti += [f"V_{p}" for p in range(self.lmax)]
        latenti += [f"J_{p}" for p in range(10)]
        latenti += [f"ORIG_{p}_{c}" for p in range(10) for c in CIFRE]
        latenti += [f"JO_{p}" for p in range(10)]
        latenti += ["ORIGINE", "SCARTOPID", "CAMBIOPID"]
        latenti += ["ULT_" + k for k in RIPETIBILI]
        latenti += ["SFIDA1", "SFIDA2", "SFIDA3", "PROVATO", "SEGUITA"]
        return ([(n, "ingresso_continuo") for n in continui] +
                [(n, "memoria_latente") for n in latenti] +
                [(n, "uscita_continua") for n in uscite])

    def regole(self, u, parola, richiesta, lettere, term, iniziativa):
        # Tre celle di H sono pilotate dall'operatore dell'esperimento 09.
        for nome in ("MCPU", "MRAM", "MACCORDO"):
            u("relu", "registro_" + nome, {}, 0, {nome: 1})
        # La prima identità osservata resta nello stato anche dopo un riavvio.
        # Il confronto delle cifre è indipendente dall'ingresso RIPRESO.
        pid = {f"PID_0_{c}": 1 for c in CIFRE[1:]}
        u("step", "pid_presente", pid, -.5, {"PROCESSO": 1})
        u("step", "origine_acquisita", {**pid, "ORIGINE": 1}, -.5, {"ORIGINE": 1})
        for p in range(10):
            for c in CIFRE:
                oggi, primo = f"PID_{p}_{c}", f"ORIG_{p}_{c}"
                u("step", "ricorda_" + oggi, {primo: 2, oggi: 1, "ORIGINE": -1}, -.5, {primo: 1})
                for a, b in ((oggi, primo), (primo, oggi)):
                    u("step", "differenza_" + a, {a: 1, b: -1, "ORIGINE": 1}, -1.5, {"SCARTOPID": 1})
        u("step", "processo_cambiato", {"SCARTOPID": 1}, -.5, {"CAMBIOPID": 1})
        # La previsione è la copia del bit emesso. Una contraddizione annulla la
        # sequenza di conferme, un filo sempre a zero non supera la verifica.
        u("step", "impulso", {"SONDA": -1, "R_sfida": -1}, .5, {"SONDA": 1})
        # Un giro di pausa nel cambio di bit. Un oscillatore esterno allineato
        # fin qui continua a cambiare. Il nucleo non vede il tipo di collegamento.
        u("step", "cambia_ritmo", {"SONDA": 1, "R_sfida": 1, "VERIFICATO": 1}, -2.5, {"SONDA": 1})
        u("step", "ritmo_invariato", {"SONDA": -1, "R_sfida": 1, "VERIFICATO": -1}, -.5, {"SONDA": 1})
        u("step", "inizia_prova", {"R_sfida": 1, "VERIFICATO": 1}, -1.5, {"SFIDA1": 1})
        for i in (1, 2):
            u("step", f"attendi_ritorno_{i}", {f"SFIDA{i}": 1}, -.5, {f"SFIDA{i+1}": 1})
        # L'iniziativa dopo il silenzio fa una prova anche senza una richiesta.
        # È sufficiente una sola volta. Se il ritorno è già incoerente si astiene.
        libero = {**iniziativa, "TURNO": -g.M, "R_sfida": -g.M, "PROVATO": -g.M}
        u("step", "prova_spontanea", {**libero, "VERIFICATO": g.M}, -g.Q_NOIA - g.M,
          {"R_sfida": 1}, narra=1)
        richiesta("invita_alla_prova", "annoio", {**libero, "VERIFICATO": -g.M, "INVITO": -g.M}, -g.Q_NOIA)
        # Ricordo della prova conclusa, distinto dalla lettura passiva corrente.
        u("step", "ricordo_prova", {"PROVATO": 1, "SFIDA3": 1}, -.5, {"PROVATO": 1})
        u("step", "esito_prova", {"SFIDA3": 1, "VERIFICATO": 1}, -1.5, {"SEGUITA": 1})
        u("step", "mantieni_esito", {"SEGUITA": 1, "SFIDA3": -1}, -.5, {"SEGUITA": 1})
        richiesta("variazione_seguita", "segue", {"SFIDA3": 1, "VERIFICATO": 1}, -1.5)
        richiesta("variazione_persa", "non_segue", {"SFIDA3": 1, "VERIFICATO": -1}, -.5)
        u("step", "impulso_assente", {"SONDA": 1, "RITORNO": -1}, -.5, {"ERRORE": 1})
        u("step", "impulso_estraneo", {"SONDA": -1, "RITORNO": 1}, -.5, {"ERRORE": 1})
        for bias, segno in [(1, 1), (-3, -1)]:
            u("relu", f"conferme_{bias}", {"CONFERME": 1, "ERRORE": -8}, bias, {"CONFERME": segno})
        u("step", "ritorno_coerente", {"CONFERME": 1, "ERRORE": -8, "PROCESSO": 1},
          -4.5, {"VERIFICATO": 1}, narra=2)
        richiesta("perdo_riscontro", "perso", {"VERIFICATO": 1, "ERRORE": 1}, -1.5, extra={"PERSO": 1})
        u("step", "tieni_perdita", {"PERSO": 1, "VERIFICATO": -1}, -.5, {"PERSO": 1})
        richiesta("ritrovo_riscontro", "ritrovato", {"PERSO": 1, "VERIFICATO": 1}, -1.5)
        for sensore in ("CPU", "RAM"):
            u("step", "leggi_" + sensore, {sensore: 1}, -.5, {"ALTA_" + sensore: 1})
        u("step", "campione_valido", {"REGISTRATO": 1, "CAMPIONE": 1, "F": 1, "INNESTO": 4},
          -4.5, {"REGISTRATO": 1})

        # L'orecchio consegna una parola con CAR_spazio e poi una riga con CAR_invio.
        for w in PAROLE:
            q = "Q_" + w
            ing, n = parola(w)
            u("step", "ascolta_" + w, {**ing, q: -1}, .5 - n, {q: 1})
            u("step", "tieni_" + w, {q: 1, "CAR_invio": -1}, -.5, {q: 1})
        u("relu", "conta_parole", {"QUANTE": 1, "CAR_spazio": 1, "CAR_invio": -g.M}, 0, {"QUANTE": 1})
        u("step", "troppo_lunga", {f"L_{self.lmax}": 1, **lettere, "OLTRE": -1}, -1.5, {"OLTRE": 1})
        u("step", "tieni_oltre", {"OLTRE": 1, "CAR_spazio": -1}, -.5, {"OLTRE": 1})
        u("step", "nome_eccessivo", {"OLTRE": 1, "CAR_spazio": 1}, -1.5, {"TROPPO": 1})
        for w, condizioni in [("chiamo", ["mi"]), ("chiamami", []), ("e", ["nome", "mio"])]:
            ing, n = parola(w)
            u("step", "prima_nome_" + w, {**ing, **{"Q_" + c: 1 for c in condizioni},
                                         "Q_come": -1, "Q_non": -1},
              .5 - n - len(condizioni), {"PRENOME": 1})
        u("step", "aspetta_nome", {"PRENOME": 1, **{k: -1 for k in term}}, -.5, {"PRENOME": 1})
        u("step", "ricevi_nome", {"PRENOME": 1, "CAR_spazio": 1}, -1.5, {"OFFERTA": 1})
        u("step", "troppe_parole", {"OFFERTA": 1, "MULTIPLO": 1, "CAR_invio": -2}, -.5, {"MULTIPLO": 1})

        # Tre passaggi ricorrenti. D registra le ipotesi, R ne sceglie una,
        # DIRE mette in coda una frase secondo lo stato in quel momento.
        prima = {}
        for chiave, casi in INTENTI.items():
            d, r = "D_" + chiave, "R_" + chiave
            for j, caso in enumerate(casi):
                ing = {"CAR_invio": 1, "PAROLA": 1}
                extra = {}
                for w in caso.split():
                    if w == "@SINGOLA":
                        extra["QUANTE"] = -0.5
                    elif w == "@UGUALE":
                        extra["DIFF"] = -1
                    else:
                        ing[w[1:] if w.startswith("@") else "Q_" + w] = 1
                if chiave == "libero":
                    extra.update({"Q_" + w: -1 for w in PAROLE})
                bias = .5 - len(ing) + (.5 if "QUANTE" in extra else 0)
                u("step", f"domanda_{chiave}_{j}", {**ing, **extra}, bias, {d: 1})
            u("step", "scelgo_" + chiave, {d: 1, **prima}, -.5, {r: 1}, narra=1)
            prima[d] = -g.M
        occupato = ["CAR_invio", "PARLANDO", "STAI", "MACCHINA", "SFIDA1", "SFIDA2", "SFIDA3"]
        occupato += [p + k for p in ("D_", "R_") for k in INTENTI]
        occupato += ["DIRE_" + k for k, _ in self.frasi]
        u("step", "turno_di_parola", {k: 1 for k in occupato}, -.5, {"TURNO": 1})
        for tema in TEMI:
            t = "T_" + tema
            u("step", "tema_" + tema, {"R_" + tema: 1}, -.5, {t: 1})
            u("step", "mantieni_" + tema, {t: 1, **{"R_" + k: -1 for k in INTENTI if k != "ora"}}, -.5, {t: 1})
        u("step", "tema_sfida", {"R_sfida": 1}, -.5, {"T_prova": 1})

        # Nome separato dall'eco e cancellabile. Il nuovo nome è copiato da ECO
        # solo dopo che la regola di presentazione è stata scelta.
        u("step", "scrivi_nome", {"R_salva": 1, "R_libero": 1}, -.5, {"SCRIVI": 1})
        for p in range(self.lmax):
            for c in g.LETTERE:
                lettera = f"N_{p}_{c}"
                u("step", "copia_" + lettera, {f"ECO_{p}_{c}": 1, "SCRIVI": 1}, -1.5, {lettera: 1})
                u("step", "tieni_" + lettera, {lettera: 1, "SCRIVI": -1, "R_cancella": -1},
                  -.5, {lettera: 1})
        u("step", "conosco_nome", {"SCRIVI": 1, "CONOSCO": 1, "R_cancella": -2}, -.5, {"CONOSCO": 1})
        u("step", "attendo_nome", {"ATTESANOME": 1, "CAR_invio": -1}, -.5, {"ATTESANOME": 1})
        u("step", "invito", {"INVITO": 1, "DIRE_annoio": 1, "DIRE_istruzioni": 1, "CAR_invio": -3},
          -.5, {"INVITO": 1})

        def di(azione, frase, *condizioni, extra=None):
            ing = {"R_" + azione: 1}
            for cond in condizioni:
                ing[cond.lstrip("!")] = -1 if cond.startswith("!") else 1
            bias = .5 - sum(v > 0 for v in ing.values())
            tema = next((k[2:] + "_" for k in condizioni if k.startswith("T_")), "")
            richiesta(f"rispondi_{azione}_{tema}{frase}", frase, ing, bias, extra=extra)

        for azione, frase in {"cancella": "dimenticato", "salva": "presenta", "libero": "presenta",
                              "rifiuta": "va_bene", "ripeti": "giadetto", "ignoto": "noncapisco",
                              "limite": "limite", "istruzioni": "istruzioni", "nucleo": "nucleo",
                              "spiega": "spiega", "ciao": "ciao", "prego": "prego",
                              "dove": "dove"}.items():
            di(azione, frase)
        for k in ("zitto", "stai", "macchina"):
            u("step", "richiesta_" + k, {"R_" + k: 1}, -.5, {k.upper(): 1})
        di("chiedi", "chiedi", extra={"ATTESANOME": 1})
        di("pid", "pid", "PROCESSO")
        di("pid", "senza_pid", "!PROCESSO")
        di("origine", "primo_pid", "ORIGINE")
        di("origine", "senza_pid", "!ORIGINE")
        di("cambio", "pid_uguale", "PROCESSO", "!CAMBIOPID")
        di("cambio", "pid_diverso", "PROCESSO", "CAMBIOPID")
        di("cambio", "senza_pid", "!PROCESSO")
        di("sfida", "prova_no", "!VERIFICATO")
        di("esito", "mai_provato", "!PROVATO", extra={"INVITO": 1})
        di("esito", "esito_si", "PROVATO", "SEGUITA")
        di("esito", "esito_no", "PROVATO", "!SEGUITA")
        di("lungo", "nome_lungo", extra={"ATTESANOME": 1})
        di("ricordi", "utente", "CONOSCO")
        di("ricordi", "mem_corpo", "!CONOSCO", "REGISTRATO")
        di("ricordi", "mem_vuota", "!CONOSCO", "!REGISTRATO")
        di("ripresa", "risveglio", "RIPRESO")
        di("ripresa", "prima_volta", "!RIPRESO")
        for tema in TEMI:
            for azione, vincoli in [(tema, []), ("ora", ["T_" + tema])]:
                def risposta(frase, *cond, extra=None):
                    di(azione, frase, *vincoli, *cond, extra=extra)
                if tema == "io":
                    risposta("io_chiedo", "VERIFICATO", "!CONOSCO", extra={"ATTESANOME": 1})
                    risposta("io", "VERIFICATO", "CONOSCO")
                    risposta("io_incerto", "!VERIFICATO")
                elif tema == "utente":
                    risposta("utente", "CONOSCO")
                    risposta("chiedi", "!CONOSCO", extra={"ATTESANOME": 1})
                elif tema == "prova":
                    risposta("prova_si", "VERIFICATO")
                    risposta("prova_no", "!VERIFICATO")
                elif tema == "innesto":
                    risposta("con", "INNESTO")
                    risposta("senza", "!INNESTO")
                elif tema == "sensori":
                    risposta("sensori_veri", "!SIMULATO", "SENSORI")
                    risposta("sensori_finti", "SIMULATO")
                    risposta("sensori_spenti", "!SIMULATO", "!SENSORI")
                else:
                    flag = "ALTA_" + tema.upper()
                    risposta(tema + "_su", "SENSORI", flag)
                    risposta(tema + "_giu", "SENSORI", "!" + flag)
                    risposta("sensori_spenti", "!SENSORI")
        di("ora", "contesto", *["!T_" + t for t in TEMI])
        for nome in RIPETIBILI:
            di("ripeti_frase", nome, "ULT_" + nome)
        di("ripeti_frase", "nessuna_frase", *["!ULT_" + nome for nome in RIPETIBILI])
        di("registra", "registrato", "INNESTO", "SENSORI", extra={"CAMPIONE": 1})
        di("registra", "senza", "!INNESTO")
        di("registra", "sensori_spenti", "INNESTO", "!SENSORI")
        for nome in ("cpu", "ram"):
            azione = "prima_" + nome
            di(azione, "senza", "!INNESTO")
            di(azione, "niente", "INNESTO", "!REGISTRATO")
            # Sotto soglia il registro si astiene. Le due sottrazioni tolgono
            # la richiesta di astensione quando il ricordo è abbastanza forte.
            m = "M" + nome.upper()
            porta = {"R_" + azione: g.M, "INNESTO": g.M, "REGISTRATO": g.M}
            u("step", "incerto_" + nome, porta, -3*g.M + .5, {"DIRE_debole": 1})
            for segno, esito in [(1, "su"), (-1, "giu")]:
                u("step", "rileggo_" + nome + "_" + esito, {**porta, m: segno}, -3*g.M - .25,
                  {"DIRE_" + nome + "_prima_" + esito: 1, "DIRE_debole": -1})

    def voce(self, u, celle, inizio, emette):
        # L'ultima frase effettivamente partita, indipendentemente da quali altre
        # risposte attendono in coda. L'eco di una parola ignota non è ripetibile.
        inizi = {f"P_{inizio[k]}": -1 for k, _ in self.frasi if k != "punto"}
        for k in RIPETIBILI:
            u("step", "detto_" + k, {f"P_{inizio[k]}": 1}, -.5, {"ULT_" + k: 1})
            u("step", "ricordo_" + k, {**inizi, "ULT_" + k: 1}, -.5, {"ULT_" + k: 1})
        self._leggi(u, celle, inizio, emette, ("utente", "presenta"), "N", "V", self.lmax, g.LETTERE)
        self._leggi(u, celle, inizio, emette, ("pid",), "PID", "J", 10, CIFRE)
        self._leggi(u, celle, inizio, emette, ("primo_pid",), "ORIG", "JO", 10, CIFRE)

    @staticmethod
    def _leggi(u, celle, inizio, emette, chiavi, registro, puntatore, limite, simboli):
        for j, (chiave, _, fine) in enumerate(celle):
            if fine and chiave in chiavi:
                for c in simboli:
                    u("step", "apri_" + chiave + "_" + c, {f"P_{j}": 1, "TICK": 1, f"{registro}_0_{c}": 1},
                      -2.5, {puntatore + "_0": 1, **emette(c)})
        for p in range(limite):
            v = f"{puntatore}_{p}"
            u("step", "pausa_" + v, {v: 1, "TICK": -1}, -.5, {v: 1, "PARLANDO": 1})
            fine = {v: 1, "TICK": 1}
            if p + 1 < limite:
                for c in simboli:
                    n = f"{registro}_{p+1}_{c}"
                    u("step", f"leggi_{v}_{c}", {v: 1, "TICK": 1, n: 1}, -2.5,
                      {f"{puntatore}_{p+1}": 1, **emette(c)})
                    fine[n] = -1
            u("step", "fine_" + v, fine, -1.5, {f"P_{inizio['punto']}": 1, **emette(".")})


if __name__ == "__main__":
    dest = Path(__file__).parent / "pesi" / "adam0-io.pesi"
    n, h, nz = g.scrivi(dest, Io())
    print(f"scritto {dest.name} · rete {n}-{h}-{n} · {nz} pesi non nulli")
