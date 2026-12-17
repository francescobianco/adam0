# Studio: una rete chiusa stabile nel mondo reale, a qualunque velocità giri

Esperimento di riferimento: `experiments/exp07_sine_clock.py`, banco 07 della pagina web.

Per i limiti delle generalizzazioni si veda la
[nota critica, sezione 4](critica-reti-chiuse.md#4-il-tempo-reale-richiede-una-specifica-del-mondo).
Include un esempio di composizione esatta dei passi con una mappa non invertibile.

## 1. Il problema

Una rete chiusa conta **giri**, non secondi. Il giro però lo fa un mezzo fisico: una CPU,
un simulatore, un circuito, un clock. Se il mezzo accelera o rallenta, una rete che conta
solo i giri cambia il suo comportamento *nel tempo reale*.

Il generatore ingenuo dell'esperimento 07 lo mostra. Nello stesso esperimento ci sono anche
un generatore **con memoria** (sezione 2) e uno **senza memoria** (sezione 3.6). Ruota di 36° a ogni giro ed è tarato
per 20 giri/s:

| clock (giri/s) | 1 | 3 | 5 | 10 | 20 | 50 | 200 |
|---|---|---|---|---|---|---|---|
| frequenza reale dell'ingenuo | 0,10 Hz | 0,29 Hz | 0,49 Hz | 0,99 Hz | **2,00 Hz** | 5,04 Hz | 20,01 Hz |

È giusto solo alla velocità per cui è stato tarato. Il comportamento non appartiene alla
rete: appartiene alla coppia rete + mezzo.

## 2. La soluzione costruita

Il generatore con tempo ha uno strato di taglio di 3 neuroni:

- **DT**: il tempo reale trascorso dall'ultimo giro. Un cronometro esterno lo **riscrive a
  ogni giro**.
- **φ**: la fase dell'onda, in giri d'onda. È memoria latente.
- **SIN**: l'uscita letta.

A ogni giro la rete calcola `φ' = (φ + f·DT) mod 1` e `SIN' = sin(2π(φ + f·DT))`. Usa solo
somme pesate, percettroni a soglia per il modulo e un'interpolazione a tratti di ReLU per il
seno: in tutto 326 neuroni nascosti.

Risultati, con il periodo del clock che varia a caso del ±30% a ogni giro:

| clock (giri/s) | campioni per ciclo | errore max rispetto a sin(4πt) | frequenza misurata |
|---|---|---|---|
| 1 | 0,5 | 1,2·10⁻³ | 0,33 Hz (alias) |
| 3 | 1,5 | 1,2·10⁻³ | 0,92 Hz (alias) |
| 5 | 2,5 | 1,2·10⁻³ | 1,96 Hz |
| 10 | 5 | 1,2·10⁻³ | **2,00 Hz** |
| 20 | 10 | 1,2·10⁻³ | **2,00 Hz** |
| 50 | 25 | 1,2·10⁻³ | **2,00 Hz** |
| 200 | 100 | 1,2·10⁻³ | **2,00 Hz** |

L'errore di 1,2·10⁻³ è tutto dovuto all'interpolazione del seno con 64 tratti per ciclo. La
fase non accumula deriva: dopo 600 secondi l'errore è lo stesso.

## 3. Cosa deve avere una rete per essere indipendente dal mezzo

### 3.1 Deve ricevere il tempo

Una rete deterministica che vede solo il proprio stato non può sapere quanto è durato un
giro. L'informazione sul tempo deve arrivarle da fuori, in uno di tre modi:

1. **Come input continuo.** Un cronometro scrive DT a ogni giro: è la soluzione
   dell'esperimento 07.
2. **Come timer a decadimento letto in continuo.** Un segnale fisico che decade nel tempo
   reale, come un condensatore che si scarica o una concentrazione che si smaltisce, viene
   riscritto a ogni giro in un neurone d'ingresso. La rete legge il tempo come la
   differenza tra due letture. È lo stesso principio del punto 1 con un sensore diverso, ed
   è quello che il mondo fisico offre naturalmente.
3. **Essere essa stessa un mezzo a tempo continuo.** Un neurone biologico o un circuito
   analogico hanno costanti di tempo fisiche: il "giro" non esiste, e il tempo è già nella
   fisica. Una rete simulata invece il tempo lo deve ricevere.

### 3.2 Il passo deve comporsi bene

Sia `s' = Φ(s, DT)` il giro della rete. Perché il comportamento non dipenda da come è stato
campionato il tempo, fare un giro di durata `a` e poi uno di durata `b` deve equivalere a
un solo giro di durata `a + b`:

```
Φ(Φ(s, a), b) = Φ(s, a + b)
```

È la proprietà di **semigruppo** dei flussi dei sistemi dinamici a tempo continuo. Una rete
che la rispetta è il campionamento esatto di un sistema continuo, e il clock decide solo
*quanti* campioni vediamo, non *cosa* succede. Il generatore con tempo la rispetta per
costruzione: le fasi si sommano. Il generatore ingenuo non ha nemmeno un argomento DT.

### 3.3 Il tempo deve entrare in modo additivo, quindi lo stato va scelto bene

Una rete fatta di somme pesate e attivazioni fisse sa **sommare** DT allo stato, ma non sa
**moltiplicare** DT per lo stato. Per esempio, ruotare (X, Y) di un angolo proporzionale a DT
richiederebbe prodotti tra input e stato.

La via d'uscita è scegliere coordinate in cui il passare del tempo è una traslazione. Per
un'oscillazione la coordinata giusta è la **fase**: in fase, l'evoluzione è `φ + f·DT`, una
somma. Nella teoria dei sistemi dinamici è la *riduzione di fase* degli oscillatori (Winfree,
Kuramoto) e, più in generale, il teorema del *flow box*: vicino a ogni punto non di
equilibrio esistono coordinate in cui il flusso è una traslazione.

Se invece la rete deve tenere uno stato in coordinate "fisiche", come posizione e velocità,
le restano due strade:
- **neuroni moltiplicativi** (unità sigma-pi, porte), fuori dal modello attuale;
- **DT quantizzato**: con ReLU si può "accendere" la sottorete giusta per ogni valore di
  DT, ma i valori di DT diventano un elenco finito.

Questa è la conseguenza più importante per Adam0. **L'indipendenza dal mezzo non è solo
un ingresso in più: è una scelta delle coordinate in cui la rete tiene il proprio stato.**

### 3.4 Il mezzo limita ciò che si vede, non ciò che la rete fa

Sotto i 4 giri/s, cioè meno di 2 campioni per ciclo (limite di Nyquist), i campioni della
rete con tempo sono **ancora esatti**: l'errore resta 1,2·10⁻³. Chi li guarda vede però
un'onda alla frequenza sbagliata: 0,33 Hz a 1 giro/s, 0,92 Hz a 3 giri/s. È l'**aliasing**.

Va quindi separata la **correttezza della rete**, che non dipende dal clock, dalla
**qualità della lettura**, che dipende dai campioni per ciclo. Un clock lento non rende la
rete sbagliata: la rende poco osservabile.

### 3.5 Jitter e ritardo

- **Jitter.** Se il periodo del clock varia a caso, la rete con tempo non se ne accorge,
  perché misura ogni DT. Il ±30% di jitter dell'esperimento non cambia l'errore.
- **Ritardo.** Tra la misura di DT e l'uscita passa il tempo di calcolo. Una rete che
  conosce il proprio ritardo medio può compensarlo sommando alla fase un anticipo fisso: è
  una forma di predizione. Non è ancora stato provato.

### 3.6 Il generatore senza memoria: dove finisce la memoria

Il terzo generatore è un riflesso puro. A ogni giro il cronometro riscrive il neurone T con
il **tempo assoluto** dall'accensione, e la rete calcola `SIN = sin(2π·2·T)` dal solo input
di quel giro. Nessun neurone porta informazione al giro successivo: la memoria effettiva è
zero (proposizione P8).

| | con memoria (DT + fase) | senza memoria (T assoluto) |
|---|---|---|
| neuroni nascosti | 326 | 3900 |
| errore, entro 30 s | 1,2·10⁻³ | 1,2·10⁻³ |
| frequenza da 10 a 200 giri/s | 2,00 Hz | 2,00 Hz |
| dopo 30 s | continua | **tace** (errore fino a 1) |
| quanto tempo copre | illimitato | 30 s, circa 130 neuroni al secondo |

Funziona, ma a due condizioni che mostrano dove è finita la memoria:

1. **La memoria si è spostata nel mondo.** T non arriva dal nulla: il cronometro somma i DT,
   cioè fa lui l'integrazione che nell'altro generatore fa la fase φ. Togliere la memoria
   dalla rete significa chiedere a chi scrive l'input di averne una.
2. **Il costo cresce con l'orizzonte.** Con un solo strato nascosto di ReLU, una funzione che
   oscilla per N cicli richiede almeno un tratto lineare per ogni pezzo di ogni ciclo,
   quindi un numero di neuroni proporzionale al tempo coperto. La rete con memoria comprime
   tutta la storia in un solo numero, la fase, e copre un tempo illimitato con 326 neuroni.

In questo esperimento **la memoria è compressione del passato**. Senza memoria la rete deve
avere un pezzo di sé per ogni istante che può incontrare. Con la memoria le basta un pezzo
per ogni punto dell'onda.

## 4. Implicazioni per la teoria della mente

1. **Una nuova distinzione operativa**: input **continui**, riscritti a ogni giro, e input
   **a richiesta**, scritti solo quando arriva un evento. È sviluppata nella Teoria delle
   Configurazioni d'Anello (`docs/teoria-configurazioni-anello.md`, sezione 7).
2. **Applicazioni perpetue nel mondo reale.** Hanno bisogno di input continui di tempo,
   oppure di girare su un mezzo a tempo continuo. Le applicazioni troncabili che raccontano
   una sequenza, come il labirinto, possono invece restare in "tempo a giri": a loro conta
   l'ordine dei passi, non la loro durata.
3. **Reti profonde.** Una rete feedforward profonda è un anello srotolato con un numero
   fisso di giri e senza DT: vive in tempo a giri. Una rete chiusa che deve agire nel mondo
   fisico deve diventare consapevole del tempo.
4. **Analogia biologica.** Un organismo non riceve DT, ma i suoi neuroni sono mezzi a tempo
   continuo e la chimica decade nel tempo reale. Il timer a decadimento letto in continuo è
   l'equivalente simulato di questa proprietà. Risolve la differenza tra "contare gli input"
   e "misurare il tempo" emersa discutendo l'esperimento 06.

## 5. Esperimenti successivi proposti

- **Frequenza a richiesta.** Lo stesso generatore con un input a richiesta, la frequenza
  desiderata, oltre al DT continuo. Il cambio di frequenza deve avvenire senza salti di fase:
  verifica la congettura P7 della teoria (serve memoria).
- **Timer a decadimento al posto di DT.** Il cronometro scrive un segnale che decade, per
  esempio `e^(−t/τ)` dall'ultimo azzeramento, invece di DT. La rete deve ricavare il tempo da
  questo segnale.
- **Memoria dei numeri nel tempo.** L'esperimento 06 rifatto con tracce che si spengono in
  secondi reali invece che in numero di input.
- **Oscillatore in coordinate fisiche.** Un oscillatore che tiene (X, Y) invece della fase
  e riceve DT. Serve a misurare quanto costa farlo senza moltiplicazioni (DT quantizzato con
  ReLU).
