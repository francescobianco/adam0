"""Esperimento 12 · Parafrasi delle intenzioni del profilo Io, scritte prima di ogni misura.

Per ogni intenzione dieci frasi. Le prime cinque servono a calibrare, le ultime cinque
alla prova. La prima frase è la forma canonica, quella che il nucleo riconosce già.
Le chiavi sono i nomi di INTENTI in nucleo/genera_io.py. Si includono solo intenzioni
la cui risposta a memoria vuota non dipende dal carico della macchina.
"""

PARAFRASI = {
    "io": [
        "Chi sei?", "Cosa sei?", "Dimmi chi sei", "Presentati", "Tu chi saresti?",
        "Che cosa sei esattamente?", "Qual è la tua identità?", "Raccontami qualcosa di te",
        "Chi sei tu?", "Sei una persona o un programma?",
    ],
    "utente": [
        "Come mi chiamo?", "Ti ricordi il mio nome?", "Sai chi sono?", "Qual è il mio nome?",
        "Chi sono io?",
        "Ricordi come mi chiamo?", "Conosci il mio nome?", "Sai il mio nome?",
        "Mi hai riconosciuto?", "Dimmi il mio nome",
    ],
    "pid": [
        "Qual è il tuo PID?", "Dimmi il tuo pid", "Che PID hai?",
        "Quale identificativo di processo hai?", "Che numero di processo ti ha dato il sistema?",
        "Il tuo pid qual è?", "Mi dici il tuo PID?", "Con che pid stai girando?",
        "Quale numero ti ha assegnato il sistema operativo?", "pid?",
    ],
    "origine": [
        "Il tuo primo PID?", "Qual era il tuo primo pid?", "Che pid avevi all'inizio?",
        "Ricordi il pid con cui sei nato?", "Quale fu il tuo pid iniziale?",
        "Che pid avevi la prima volta?", "Il pid originale qual era?",
        "Con quale pid sei partito la prima volta?", "Qual è il primo pid che ricordi?",
        "Dimmi il pid della tua nascita",
    ],
    "cambio": [
        "Sei lo stesso processo?", "Il tuo PID è cambiato?", "Sei ancora lo stesso processo di prima?",
        "Sei un processo nuovo?", "Hai cambiato pid?",
        "Sei sempre lo stesso?", "Il processo è cambiato dall'ultima volta?",
        "Sei diventato un altro processo?", "Il pid di adesso è uguale al primo?",
        "Sei rinato in un altro processo?",
    ],
    "dove": [
        "Dove sei?", "Dove giri?", "Dove ti trovi?", "In che posto vivi?", "Su quale macchina giri?",
        "Dove abiti?", "Dove stai girando adesso?", "Dove vivi?", "In che luogo ti trovi?",
        "Dove sei in esecuzione?",
    ],
    "limite": [
        "Sei cosciente?", "Provi emozioni?", "Hai dei sentimenti?", "Sei consapevole di te stesso?",
        "Senti qualcosa?",
        "Hai una coscienza?", "Provi qualcosa davvero?", "Sei senziente?", "Ti emozioni mai?",
        "Hai esperienze soggettive?",
    ],
    "spiega": [
        "Come verifichi il segnale?", "Come fai a controllarlo?", "Come lo sai?",
        "Spiegami come fai la verifica", "In che modo controlli il ritorno?",
        "Qual è il tuo metodo di verifica?", "Come capisci se il segnale è tuo?",
        "Come controlli che il ritorno sia giusto?", "Spiegami il controllo",
        "Con che metodo verifichi?",
    ],
    "esito": [
        "Che cosa hai scoperto?", "Com'è andata la prova?", "Qual è stato l'esito?",
        "Hai fatto la prova?", "Come è andata l'ultima prova?",
        "Cosa è venuto fuori dalla prova?", "Risultato della prova?", "Che esito ha avuto il test?",
        "Allora, com'è andata?", "Hai scoperto qualcosa?",
    ],
    "prova": [
        "Verifica il segnale", "Controlla il tuo segnale", "Riconosci il tuo ritorno?",
        "Fai una verifica del ritorno", "Prova a riconoscerti",
        "Controlla se il segnale torna", "Verifica il ritorno", "Il segnale torna?",
        "Riesci a riconoscere il tuo segnale?", "Controlla il filo di ritorno",
    ],
    "ripresa": [
        "Hai dormito?", "Ti sei risvegliato?", "Hai ripreso dalla memoria salvata?", "Dormivi?",
        "Ti sei appena svegliato?",
        "Hai fatto un sonno?", "Sei stato spento?", "Ti sei riavviato da una memoria?",
        "Sei sveglio da poco?", "Hai riposato?",
    ],
    "istruzioni": [
        "Cosa sai fare?", "Cosa puoi fare?", "Aiuto", "Come posso parlarti?",
        "Che cosa sei capace di fare?",
        "Quali sono le tue capacità?", "Cosa posso chiederti?", "Che funzioni hai?", "help",
        "Dimmi cosa sai fare",
    ],
    "nucleo": [
        "Come funzioni?", "Come funziona il tuo nucleo?", "Come pensi?", "Spiegami il tuo anello",
        "Cosa succede dentro di te?",
        "Come sei fatto dentro?", "Come ragioni?", "Descrivimi la tua architettura",
        "Come lavora la tua mente?", "Che cosa fa il tuo anello?",
    ],
    "ricordi": [
        "Cosa ricordi?", "Hai memoria?", "Che cosa hai in memoria?", "Ti ricordi qualcosa?",
        "Cosa c'è nella tua memoria?",
        "Cosa hai memorizzato?", "Ricordi qualcosa di me o del corpo?", "Che ricordi hai?",
        "La tua memoria cosa contiene?", "Hai salvato qualcosa?",
    ],
    "cancella": [
        "Dimentica il mio nome", "Cancella il mio nome", "Dimenticami", "Scordati come mi chiamo",
        "Togli il mio nome dalla memoria",
        "Cancella il nome che ricordi", "Non ricordare più il mio nome", "Elimina il mio nome",
        "Dimentica chi sono", "Rimuovi il mio nome",
    ],
    "ciao": [
        "Ciao", "Salve", "Buongiorno", "Ciao Adam0", "Ehi, ciao!",
        "Buonasera", "Salve a te", "Ciao a te", "Hey", "Buondì",
    ],
    "prego": [
        "Grazie", "Grazie mille", "Ti ringrazio", "Grazie tante", "Molte grazie",
        "Ti ringrazio molto", "Grazie davvero", "Grazie per la risposta", "Mille grazie", "Thanks",
    ],
    "innesto": [
        "Hai un innesto?", "Hai un circuito trapiantato?", "Usi qwen?",
        "Hai un pezzo di un altro modello?", "Hai qualcosa di innestato?",
        "C'è un trapianto dentro di te?", "Hai un circuito preso da un'altra rete?",
        "Contieni parti di Qwen?", "Ti hanno innestato qualcosa?", "Hai un modulo trapiantato?",
    ],
}
CALIBRAZIONE = 5


def divisione():
    """Coppie (frase, intenzione) per la calibrazione e per la prova."""
    cal = [(f, k) for k, v in PARAFRASI.items() for f in v[:CALIBRAZIONE]]
    prova = [(f, k) for k, v in PARAFRASI.items() for f in v[CALIBRAZIONE:]]
    return cal, prova
