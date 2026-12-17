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

### Dove agiscono

[`experiments/exp13_dove.py`](../experiments/exp13_dove.py) · `make dove`

Ogni prova applica **una sola macchia puntiforme** (raggio 0, magnitudo 1), cioè altera o
crea una sola connessione. In W1 la cella collega un neurone dello stato a una regola, cioè
a un nascosto del generatore. In W2 collega una regola a un neurone dello stato.
Per ogni modo si fanno 3.000 prove sullo stesso copione. Gli effetti si raggruppano per
famiglia, cioè il nome del neurone senza indici: `nastro_avanti_12` → `nastro_avanti`.

| Modo | Voce cambiata | Stato cambiato | Effetti dalle 10 origini più frequenti |
|---|---:|---:|---:|
| pesi esistenti | 6,3% | 9,9% | 41% |
| tutte le celle | 7,6% | 11,4% | 11% |

**Pesi esistenti: il danno sta nel nastro della voce e nel suo orologio.**

| Matrice · famiglia toccata | Prove | Voce cambiata | Perdita media |
|---|---:|---:|---:|
| W1 · regola `nastro_avanti` | 77 | 40,3% | 17,1% |
| W1 · regola `nastro_tieni` | 98 | 24,5% | 10,8% |
| W1 · regola `eco_avanti` | 70 | 22,9% | 4,8% |
| W1 · origine `TICK` | 120 | 27,5% | 15,1% |
| W1 · origine `CAR_invio` | 107 | 15,9% | 2,1% |
| W1 · regola `tieni` | 63 | 3,2% | 0,7% |

`P_j` è il puntatore al carattere j del nastro della voce e `TICK` vale 1 quando è il
momento della lettera successiva ([`genera_pesi.py`](../nucleo/genera_pesi.py)).
`nastro_avanti_j` scatta con P_j + TICK − 1,5 e `nastro_tieni_j` con P_j − TICK − 0,5:
il margine dalla soglia è 0,5. Un peso alterato di magnitudo 1 basta a farle scattare
quando non devono, e una lettera esce in anticipo, in ritardo o non esce. I registri che conservano le parole (`tieni`) sono molto più robusti.

**Tutte le celle: il danno è diffuso, e conta l'origine sempre attiva.**

| Matrice · famiglia toccata | Prove | Voce cambiata | Perdita media |
|---|---:|---:|---:|
| W2 · regola d'origine `battito` | 50 | 52,0% | 41,0% |
| W2 · regola d'origine `nastro_avanti` | 214 | 15,4% | 1,7% |
| W1 · regola `nastro_avanti` | 228 | 10,1% | 1,2% |
| W1 · neurone d'origine `ECO` | 325 | 2,2% | 0,3% |

Una connessione nuova fa danno quando parte da un neurone che è attivo spesso. Le unità
del battito oscillano sempre e portano il loro ritmo dove arrivano. Fra le origini più
dannose di W1 ci sono anche gli ingressi continui `MACCHINA`, `SENSO`, `EVENTO` e
`QUIETE`, ma con poche prove ciascuno. Le origini che restano a zero durante il copione,
come gran parte dei registri `ECO`, non trasmettono nulla anche se collegate.

**Dove si propaga.** Nel nucleo si scostano soprattutto `PARLA` e `PARLANDO` (6–8% delle
macchie) e `DIFF` (3–5%). Le macchie sui pesi che entrano in `BATTITO` ne cambiano lo stato
in tutte le 15 prove senza cambiare la voce: il battito è un'uscita che la voce non legge.

Questo spiega la prima mappa. Una macchia larga sui pesi esistenti colpisce poche
famiglie, spesso robuste. Molte macchie puntiformi su tutte le celle hanno buone
probabilità di creare un collegamento da un'unità sempre attiva.

**Limiti.** Le famiglie con 30–100 prove hanno un'incertezza di circa ±10 punti.
Il copione usa solo alcune funzioni: una macchia su un registro che il copione non usa
risulta innocua, ma potrebbe non esserlo in un altro dialogo. L'effetto dipende anche
dal segno del rumore, che qui è casuale.

### Che cosa cambiano

[`experiments/exp13_cosa.py`](../experiments/exp13_cosa.py) · `make cosa`

Si rieseguono le 419 macchie puntiformi della fase precedente che cambiano la voce,
conservando l'istante di ogni frase. Le frasi pulite e macchiate si allineano e ogni
differenza riceve una categoria: **ritardo** (stesso testo, istante diverso), **lettere**
(testo simile ma alterato), **altra frase** (un'altra frase intera del repertorio),
**mancante**, **in più**, **corrotta** (testo fuori repertorio e diverso dall'atteso).

| Modo | Macchie | Ritardo | Lettere | Altra frase | Mancante | In più | Corrotta |
|---|---:|---:|---:|---:|---:|---:|---:|
| pesi esistenti | 190 | 5,2% | 17,8% | 7,3% | **54,7%** | 1,6% | 13,4% |
| tutte le celle | 229 | 16,6% | 12,8% | 4,1% | 12,6% | 6,2% | **47,7%** |

- **Sui pesi esistenti la voce si zittisce.** Una macchia sulle regole del nastro in W1
  (`nastro_avanti`, `nastro_tieni`) blocca il puntatore: 77–83% delle differenze sono frasi
  mancanti, perché dopo il blocco non esce più nulla.
- **L'eco sbaglia frase.** Le macchie su `eco_copia` ed `eco_tieni`, che confrontano la
  parola nuova con quelle già sentite, fanno dire un'altra frase del repertorio nel 50–56%
  dei casi. Il nucleo crede di aver già sentito una parola, o il contrario.
- **Le uscite del nastro sbagliano lettere.** In W2 `nastro_avanti` decide quale lettera
  esce: 52% lettere alterate, 35% testo corrotto.
- **Le connessioni nuove corrompono.** Il battito porta il suo ritmo nella voce: 73% testo
  corrotto. Le macchie sulle uscite dei registri (W2 `tieni`) producono soprattutto ritardi (61%).

L'ipotesi lasciata alla fase precedente, «il nastro dà ritardi e lettere perse», è vera
solo in parte. Sui pesi esistenti il nastro più spesso si ferma del tutto.

### Prossimi passi

- Ripetere le tre fasi sul profilo Io, sulle reti degli esperimenti 01–08 e con altri copioni.
- Verificare che l'effetto di una connessione nuova cresca con l'attività media del
  neurone d'origine durante il copione.
- Le macchie nella zona di un innesto sono nell'[esperimento 14](esperimento-14.md).
