# Esperimenti 12–13 · Un lettore innestato e le macchie

## 12 · Un lettore innestato riconosce le parafrasi?

[`experiments/exp12_parafrasi.py`](../experiments/exp12_parafrasi.py) ·
[`nucleo/lettore.py`](../nucleo/lettore.py) ·
[`experiments/parafrasi.py`](../experiments/parafrasi.py) · `make lettore parafrasi`

**Esito negativo, secondo il criterio fissato prima della misura.** Gli embedding
e i primi strati di Qwen2.5-0.5B, usati senza gradiente come lettore a prototipi,
riconoscono il 71,1% delle parafrasi nuove. È meno di un semplice lettore a trigrammi
di lettere (74,4%), e solo 12 punti sopra la stessa architettura con pesi casuali.
Il lettore attuale del nucleo ne riconosce il 52,2%.

### Ipotesi e procedura

Il profilo Io riconosce le intenzioni con congiunzioni di parole intere (`INTENTI` in
[`genera_io.py`](../nucleo/genera_io.py)). Una parafrasi senza quelle parole cade su
«non capisco». L'ipotesi era che un pezzo di un modello linguistico, nel suo spazio
d'origine, potesse riconoscere le parafrasi senza addestramento.

- **Dati.** 18 intenzioni con una risposta distinta a memoria vuota, 10 frasi ciascuna,
  scritte prima di ogni misura. Le prime 5 calibrano, le ultime 5 sono la prova.
  La prima frase è la forma canonica.
- **Innesto.** Dalla revisione fissata dell'esperimento 09 si scaricano tokenizer.json,
  gli strati 0–3 completi di attenzione e le sole 379 righe di embedding che servono.
  Sono circa 127 MB. L'intestazione con gli offset era già fissata dal suo hash,
  i quattro strati e il tokenizer ora lo sono nel codice. Il tokenizer BPE a byte
  e il passo in avanti sono reimplementati in NumPy.
- **Lettura.** La frase segue il prefisso «Domanda:», che assorbe l'attenzione del primo
  token. Il vettore è la media degli stati nascosti sui token della frase. I prototipi
  sono le medie dei vettori di calibrazione, dopo una standardizzazione per dimensione.
  La profondità si sceglie con un leave-one-out sulla sola calibrazione.
- **Controlli.** Pesi gaussiani con i momenti di ogni tensore. Trigrammi di lettere
  con gli stessi prototipi. Il processo C con memoria vuota: una frase è riconosciuta
  se ottiene la stessa risposta della forma canonica, a parte le cifre del PID.
- **Criterio.** Successo se alla profondità scelta il lettore innestato arriva almeno
  all'80% e supera di almeno 10 punti sia il controllo casuale sia i trigrammi.

### Risultati

| Strati | Qwen, leave-one-out | Qwen, prova | Casuale, leave-one-out | Casuale, prova |
|---:|---:|---:|---:|---:|
| 0 | 55,6% | 62,2% | 44,4% | 65,6% |
| 1 | **60,0%** | **71,1%** | 40,0% | 58,9% |
| 2 | 53,3% | 66,7% | 25,6% | 54,4% |
| 3 | 51,1% | 66,7% | 30,0% | 52,2% |
| 4 | 58,9% | 72,2% | 31,1% | 43,3% |

| Lettore sulla prova | Accuratezza |
|---|---:|
| nucleo C attuale | 52,2% |
| trigrammi di lettere | 74,4% |
| Qwen, 1 strato (scelto) | 71,1% |
| casuale, 1 strato | 58,9% |

Gli errori del lettore innestato confondono intenzioni vicine nella forma.
«Il tuo pid qual è?» diventa la domanda sul primo PID, «Hai una coscienza?» la domanda
sull'innesto. La media sui token conserva le parole, non la differenza che una sola
parola come «primo» introduce.

Al crescere della profondità il controllo casuale peggiora, mentre Qwen resta fra il 67%
e il 72%. I pesi preaddestrati conservano informazione lessicale, ma in questa forma non
battono una misura di somiglianza fra lettere.

### Che cosa se ne ricava per il dialogo

Il problema pratico del nucleo è la comprensione. Un lettore per somiglianza calibrato
su poche frasi recupera circa 20 punti: 19 con Qwen, 22 con i trigrammi. Il guadagno però non richiede un
modello preaddestrato: i trigrammi bastano e si possono scrivere direttamente nei pesi.

### Limiti

- Il passo in avanti e il tokenizer non sono stati confrontati con Transformers, che
  qui non è installato. Lo sono la ricostruzione del testo e gli id di «Hello world».
- 90 frasi di prova danno un intervallo di circa ±9 punti al 95%. La differenza fra
  Qwen e trigrammi non è significativa. Il criterio però chiedeva un vantaggio di 10 punti.
- Si provano solo i primi quattro strati, la media sui token e i prototipi. Strati più
  profondi o un'altra lettura potrebbero andare meglio, ma andrebbero fissati prima.

## 13 · Macchie

[`nucleo/macchie.py`](../nucleo/macchie.py) ·
[`experiments/exp13_macchie.py`](../experiments/exp13_macchie.py) · `make macchie`

Una **macchia** è un'alterazione replicabile, a tampone, dei pesi del modello congelato.
Si macchia una copia di `nucleo/pesi/adam0.pesi` e la si mette alla prova. Il processo C
riceve solo un file di pesi e non contiene nulla che riguardi le macchie.

### Definizione

- Le matrici W1 (nascosti × stato) e W2 (stato × nascosti) sono superfici. La riga è il
  neurone di destinazione, la colonna quello di origine, nell'ordine del file dei pesi.
- Una macchia ha un centro, un **raggio** r in neuroni e una **magnitudo** m. Tocca il
  disco di celle con di² + dj² ≤ r² e somma a ciascuna un valore gaussiano di deviazione
  m · s. s è la mediana dei |pesi| non nulli della matrice, che qui vale 1 in entrambe.
- La **copertura** è la frazione delle celle di tutta la rete toccate da almeno una macchia.
  Si aggiungono macchie a caso, in proporzione all'area delle matrici, fino a raggiungerla.
- Due **modi**: su tutte le celle, che crea anche connessioni nuove, oppure solo sui pesi
  già presenti.
- Ogni insieme è replicabile dai parametri e dal seme. Il rumore della macchia k è la riga
  k di una matrice gaussiana derivata dal seme, quindi ogni macchia si può riapplicare da sola.

### Prima mappa

Rete 869-2091-869 del profilo base, copione di 900 giri con eventi, dialogo e carico.
Per ogni combinazione di magnitudo (0,01–10), copertura (0,01%–10%) e raggio (0, 3, 10)
si fanno tre semi. Le misure sono la quota di frasi del modello pulito che resta identica
(voce) e la quota di coppie (giro, neurone del nucleo) che si scosta più di 10⁻³ (stato).
Il modello pulito ripetuto è identico. Nessuno dei 432 processi si è interrotto.
I valori di ogni prova sono in [`docs/risultati/`](risultati/).

Voce conservata, media su tre semi, **tutte le celle**:

| Raggio · magnitudo | 0,01% | 0,1% | 1% | 10% |
|---|---:|---:|---:|---:|
| r = 0 · 0,01 | 35,6% | 0% | 0% | 0% |
| r = 0 · 1 | 0% | 0% | 0% | 0% |
| r = 3 · 0,01 | 86,7% | 31,5% | 0% | 0% |
| r = 3 · 1 | 15,6% | 0% | 0% | 0% |
| r = 10 · 0,01 | 90,1% | 75,5% | 0% | 0% |
| r = 10 · 1 | 76,7% | 0% | 0% | 0% |

Voce conservata, **solo pesi esistenti**:

| Raggio · magnitudo | 0,01% | 0,1% | 1% | 10% |
|---|---:|---:|---:|---:|
| r = 0 · 0,01 | 100% | 100% | 97,4% | 87,5% |
| r = 0 · 1 | 100% | 28,2% | 0% | 0% |
| r = 3 · 0,01 | 100% | 100% | 100% | 100% |
| r = 3 · 1 | 97,4% | 97,4% | 15,0% | 0% |
| r = 10 · 0,01 | 100% | 100% | 100% | 100% |
| r = 10 · 1 | 94,9% | 93,3% | 93,3% | 9,5% |

### Che cosa si osserva

1. **Le connessioni nuove pesano più delle alterazioni.** A parità di copertura e
   magnitudo, macchiare anche le celle vuote è molto più dannoso che alterare i pesi
   esistenti. Il nucleo progettato è sparso all'1%: quasi ogni cella toccata è una
   connessione che prima non c'era.
2. **Conta il numero di macchie più dell'area.** A parità di copertura, il raggio 0
   (molte macchie puntiformi) danneggia più del raggio 10 (poche macchie larghe).
   Una macchia larga cade su un solo gruppo di neuroni vicini, cioè su poche funzioni.
3. **La soglia di sensibilità sta fra 10⁻⁶ e 10⁻³.** Con 364 macchie puntiformi su
   tutte le celle, la voce resta identica fino a magnitudo 10⁻⁶ e scende al 66% a 10⁻³.
   Anche a 10⁻¹² però lo 0,1% dello stato si scosta: alcune grandezze interne hanno
   margine nullo, senza che la voce cambi.
4. **Sopra la soglia la magnitudo conta meno della copertura.** Fra magnitudo 1 e 10
   la voce cambia di pochi punti, fra coperture vicine di decine. È ciò che ci si aspetta
   da neuroni a gradino: superata la soglia, la decisione è presa.

### Prossimi passi

- **Dove cambia.** Riapplicare una macchia alla volta e attribuire ogni scostamento a
  righe e colonne, cioè ai neuroni e alle regole del generatore.
- **Che cosa cambia.** Classificare le frasi alterate: risposte diverse, silenzi,
  frasi spezzate. Confrontare le macchie sui registri, sulla voce e sulle intenzioni.
- Ripetere la mappa sul profilo Io, sulle reti degli esperimenti 01–08 e con altri copioni.
