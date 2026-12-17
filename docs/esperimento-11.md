# Esperimento 11 · Quando due impulsi possono incontrarsi

Esperimento di riferimento: [`experiments/exp11_incontro.py`](../experiments/exp11_incontro.py),
banco 11 della pagina web, `make incontro`. Generalizza la prova fra due fasi
dell'[esperimento 08](esperimenti-08-10.md#due-fasi-possono-comunicare) come proposto
nella [nota critica, sezione 5](critica-reti-chiuse.md#5-dove-cercherei-il-contributo-originale-di-adam0).

**Risultato principale.** Il primo tick in cui una sonda può dire se due impulsi erano
uguali si ricava dalla sola topologia, prima di fissare i pesi. In 740 configurazioni
e 186 588 letture la misura non ha mai smentito la previsione. Con un solo arco
aggiuntivo, l'incontro in A avviene se e solo se la distanza fra gli impulsi è multipla
del periodo del grafo.

## Il compito

L'anello ha L strati A, B, C, … con il clock a strato dell'esperimento 08. A ha un solo
neurone. Al tick 0 il bit b1 sovrascrive A, al tick d il bit b2 sovrascrive A. Dopo T
tick una sonda legge A, oppure A e un'altra fase, e deve dire se b1 = b2. Le quattro
coppie di bit sono equiprobabili, quindi una risposta a caso indovina 2 casi su 4.

Si variano la lunghezza L da 2 a 6, la distanza d da 1 a 2L, un eventuale arco aggiuntivo
s → r in ogni posizione, compresa la memoria locale s → s, e la seconda fase letta dalla sonda.

## La previsione

Si calcola su quali strati può influire ciascun bit a ogni tick. Uno strato al tempo t+1
dipende dagli strati che legge al tempo t. Al tick d la scrittura di b2 sostituisce A,
quindi una traccia di b1 presente in A in quel momento si perde. Lo stato della
raggiungibilità è finito: quando si ripete, la previsione è nota per ogni tick
successivo, e «mai» è una risposta esatta.

**Dimostrato.** Se la sonda non dipende da b1 o da b2, qualunque lettura deterministica
è una funzione di un solo bit. L'accordo è indipendente da ciascun bit preso da solo,
quindi la lettura indovina **esattamente 2 casi su 4**, con qualsiasi peso. Superare
il 50% prima del tick previsto smentirebbe il modello.

**Dimostrato.** Se la sonda può dipendere da entrambi, 4 su 4 si ottiene con una
costruzione esplicita: un neurone per strato, tutti i pesi uguali a 1, nessuna
nonlinearità. La sonda legge `N1·b1 + N2·b2`, dove Nk conta i cammini dal bit alla sonda.
I pesi positivi non si cancellano, quindi Nk ≥ 1 esattamente quando il bit è raggiungibile.
I casi di accordo valgono ±(N1+N2), quelli di disaccordo ±(N1−N2): il margine è
2·min(N1, N2) ≥ 2.

**Forma chiusa nell'anello semplice.** b1 occupa lo strato t mod L e b2 lo strato
(t − d) mod L. Se d è multiplo di L, b2 cancella b1. Altrimenti i due bit non sono mai
nello stesso strato. Una sonda sulla sola A non può quindi **mai** rispondere: le storie
di un anello semplice si intercalano senza incontrarsi. Una sonda su A e sulla fase k
risponde solo se d ≡ ±k (mod L). Il programma verifica che la raggiungibilità coincida
con questa regola per L da 2 a 6.

**Legge del periodo.** Il periodo g del grafo è il massimo comun divisore delle lunghezze
dei cammini chiusi che passano da A. Gli strati si dividono in g classi percorse in ordine
ciclico. b1 e b2 restano in classi sfasate di d, quindi si incontrano solo se g divide d.
La necessità segue da questo argomento. Che con g | d l'incontro avvenga davvero è
**verificato** su tutti gli archi singoli per L da 2 a 8, senza eccezioni.
Esempio: in un anello di 6 strati l'arco D → B crea un ciclo di 3 accanto a quello di 6,
e l'incontro in A è possibile solo per d = 3, 6, 9, 12.

## La misura

Per ogni configurazione si eseguono insieme le quattro coppie di bit. A ogni tick si
calcola la migliore lettura deterministica della sonda: i casi con valori identici sono
indistinguibili, gli altri si possono separare con una tabella. L'ordine di calcolo
degli strati è casuale a ogni tick. Tre famiglie di pesi:

- **conteggio:** la costruzione descritta sopra;
- **lineare:** pesi casuali, tre neuroni negli strati diversi da A;
- **tanh:** pesi casuali con bias e tangente iperbolica.

Ogni configurazione si legge da d+1 a d+3L tick, su tutte le sonde.

| Letture | Previsione | Esito |
|---|---|---|
| 74 763 | la topologia esclude l'accordo | sopra 2/4: **0** |
| 111 825 | la topologia lo permette | sotto 4/4: **0** |

| Famiglia | Margine minimo | 5° percentile | Letture con margine < 1e-3 |
|---|---|---|---|
| conteggio | 2,00 | 2,00 | 0,0% |
| lineare | 7,9e-12 | 3,5e-5 | 15,5% |
| tanh | 2,0e-13 | 2,8e-5 | 13,3% |

I pesi casuali confermano la previsione, ma una lettura su sette si regge su differenze
troppo piccole per uno strumento reale. La dimostrazione di successo va quindi affidata
alla costruzione a conteggio.

Configurazioni in cui l'incontro avviene prima o poi:

| L | sonda su A, senza arco | sonda su A, con un arco | A e un'altra fase, senza arco |
|---|---|---|---|
| 2 | 0/4 | 8/8 | 2/4 |
| 3 | 0/6 | 36/36 | 8/12 |
| 4 | 0/8 | 80/96 | 10/24 |
| 5 | 0/10 | 200/200 | 16/40 |
| 6 | 0/12 | 240/360 | 18/60 |

Con L = 3 e L = 5 nessun arco singolo lascia un periodo maggiore di 1, perché L è
primo e ogni nuovo ciclo è più corto di L. Con L = 4 e L = 6 alcuni archi creano cicli
di lunghezza pari o multipla di 3.

## Dove si mette l'arco

T* per L = 4, d = 1 e sonda su A (riga: origine, colonna: destinazione):

|   | A | B | C | D |
|---|---|---|---|---|
| **A →** | 4 | anello | 4 | mai |
| **B →** | mai | 5 | anello | 4 |
| **C →** | 4 | mai | 5 | anello |
| **D →** | anello | 8 | mai | 5 |

L'arco B → D dell'esperimento 08 dà T* = 4, come misurato allora. L'arco inverso D → B
crea un ciclo di 3 accanto a quello di 4: il periodo resta 1, ma i cammini si
ricompongono più tardi e l'incontro arriva al tick 8. Gli archi segnati «mai» creano un ciclo di 2 accanto a quello di 4, e d = 1 è dispari.

T* non cresce con d. Per L = 6 e arco B → D, d = 1, 2, 3, 4 danno T* = 6, 12, 15, 10.
La distanza conta per il modo in cui i cammini si ricompongono, non per quanto è lontana.

## Limiti

- A ha un solo neurone e la scrittura lo copre tutto. Con più neuroni in A, la traccia
  di b1 sopravvive nei neuroni non scritti e la previsione va fatta neurone per neurone.
- La lettura migliore è una tabella sui quattro casi. Mostra che l'informazione c'è,
  non che una lettura semplice e fissata la estragga. La costruzione a conteggio ha
  bisogno di una soglia che dipende da N1 e N2, quindi da T.
- Si studia un solo arco aggiuntivo. La necessità della legge del periodo vale per
  ogni grafo fortemente connesso, la sufficienza è verificata solo sui casi elencati.
- La sonda su due fasi aggira il limite dell'anello semplice. È la stessa scappatoia
  segnalata nella nota critica: misura la sonda, non l'anello.
