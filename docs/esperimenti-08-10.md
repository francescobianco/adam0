# Esperimenti 08–10 · Clock, trapianto e modello di sé

**Risultato principale.** Un piccolo anello può usare il risultato di una propria azione
per correggere una previsione e riferirne l'esito anche dopo un riavvio. L'azione e le
regole del dialogo sono progettate nei pesi. Il trapianto di un MLP preaddestrato
riguarda una funzione diversa, il ricordo del carico della macchina. Con interfacce
calibrate il compito riesce bene anche con pesi casuali. Questi esperimenti non stabiliscono
se ci sia esperienza soggettiva.

- [08 · Propagazione sincrona](#08--propagazione-sincrona) sviluppa la [issue 2](https://github.com/francescobianco/adam0/issues/2).
- [09 · Un circuito nel nucleo](#09--un-circuito-nel-nucleo) sviluppa la [issue 1](https://github.com/francescobianco/adam0/issues/1).
- [10 · Parlare del proprio stato](#10--parlare-del-proprio-stato) mette alla prova il processo C.
- La [valutazione critica](critica-reti-chiuse.md) raccoglie i limiti teorici, i controesempi e gli esperimenti successivi.

## Riproduzione

Dalla radice del progetto, su Linux con Make, un compilatore C, Python, NumPy e SciPy.
Le misure sono state raccolte su CPU Intel Core i5-11400 con Python 3.12.3, NumPy
1.26.4, SciPy 1.11.4 e OpenBLAS. I comandi di laboratorio impostano un thread BLAS
per strato. Le ultime cifre possono dipendere dalla libreria numerica.

```sh
make prova
make sincrono
make benchmark
make dialogo
make start
```

I [banchi 08](http://127.0.0.1:8000/#08), [09](http://127.0.0.1:8000/#09)
e [10](http://127.0.0.1:8000/#10) sono disponibili dopo `make start` o `make serve`.
Senza donatore funzionano la propagazione, la tabella delle misure, l'ospite e il
dialogo. I comandi seguenti abilitano l'esperimento completo.

```sh
make donatore
make trapianto
make dialogo-qwen
make prova
```

Solo `make donatore` contatta Hugging Face. I pesi estratti, la cache C e le tracce
rimangono locali. Il dialogo e gli esperimenti funzionano poi senza rete. Per un
controllo breve del trapianto si può usare
`OPENBLAS_NUM_THREADS=1 python3 -m experiments.exp09_graft --semi 1 --gruppi 1`.

## 08 · Propagazione sincrona

L'[esecutore](../nucleo/anello.py) conserva due vettori per ogni strato. Prima di
ogni tick gli stimoli sovrascrivono le coordinate specificate. Gli strati leggono
la stessa fotografia in sola lettura. Il calcolo scrive nel secondo insieme di
vettori. Si scambiano i due insiemi solo dopo che tutti gli strati hanno finito.
Una lettura restituisce una copia. Una matrice di stati consente di ripetere
l'esperimento su più righe indipendenti.

```python
from experiments.exp08_sync import trasporto
from nucleo.anello import Anello

rete = Anello(trasporto())
rete.tick({(0, 0): 1.0})
rete.tick({(2, 0): -0.5}, ordine=(3, 2, 1, 0))
print([x[0] for x in rete.leggi()])  # [0, 0, 1, -0.5]
```

### Latenza e simmetrie

La rete 5–10–10–10–5 ha quattro strati persistenti A, B, C e D. I due 5 indicano
lo stesso taglio. Con matrici identità rettangolari, un impulso in A al tempo zero
arriva in B al tick 1 e torna in A al tick 4. Un secondo impulso in C al tempo 1
raggiunge A al tick 3. Nessuno dei due viene cancellato al termine del giro.

| Tick dopo le scritture | A | B | C | D |
|---:|---:|---:|---:|---:|
| 1 | 0 | 1 | 0 | 0 |
| 2 | 0 | 0 | 1 | −0,5 |
| 3 | −0,5 | 0 | 0 | 1 |
| 4 | 1 | −0,5 | 0 | 0 |

Con un solo impulso unitario e guadagno 0,8 per arco, la distanza dalla traiettoria
nulla scende a 0,410 al tick 4 e a 3,94 × 10⁻¹³ al tick 128. Con guadagno +1 o −1
resta unitaria e lo stato si ripete ogni quattro tick. Cambiando segno su ciascuno
dei quattro archi il segno iniziale torna dopo un giro.

Nel [confronto](../experiments/exp08_sync.py) con pesi casuali, bias e tanh si
scrive una coordinata di ciascuno strato all'inizio di ogni giro. Ogni quattro tick
si confronta lo stato di **ogni** strato con un giro sequenziale indipendente
iniziato lì. Ordine casuale dei calcoli e rotazione dei nomi si controllano invece
a ogni tick, trasportando anche pesi, stato iniziale e stimoli. Su 20 semi e 40 giri
per seme lo scarto massimo per tutti e tre i confronti è stato zero.

### Due fasi possono comunicare?

Nell'anello semplice le traiettorie si intercalano. Per provare l'effetto di un arco
in più, si scrivono due bit ±1 in A ai tempi 0 e 1. Si osserva soltanto A al tick 4.
Al tempo 2 i bit sono rispettivamente in C e B. D calcola due uscite
`ReLU(C + pB − 1)` e `ReLU(−C − pB − 1)`. A le somma al tick successivo.

| Peso dell'arco B → D | Uscite per −−, −+, +−, ++ | Accordo corretto |
|---|---|---:|
| 0 | 0, 0, 0, 0 | 2/4 |
| 1 | 1, 0, 0, 1 | 4/4 |

Si copre l'intera tabella di verità con tutti i 24 ordini di calcolo. L'arco legge
la stessa fotografia di tutti gli altri. Con il peso a zero il secondo bit non
arriva in tempo e il limite del 50% segue dalla simmetria delle quattro coppie.

### Prestazioni

Quattro strati densi da 1.536 neuroni FP32, 37.773.312 byte di pesi e bias,
49.152 byte nei due insiemi di attivazioni. Dopo 10 tick di riscaldamento si
cronometrano 150 tick per configurazione. Il caso con un thread è seriale. Con due
o quattro si distribuiscono gli strati a un gruppo di thread e si attende la barriera.
Lo stato finale deve coincidere esattamente. Le colonne riportano le mediane di tre
esecuzioni consecutive, con gli estremi per la velocità.

| Thread | Tick/s (min–max) | p50 µs | p95 µs | GFLOP/s | GB/s logici |
|---:|---:|---:|---:|---:|---:|
| 1 | 671,8 (593,7–681,0) | 1.356,9 | 2.058,8 | 12,7 | 25,4 |
| 2 | 720,1 (607,2–730,0) | 1.309,0 | 1.963,3 | 13,6 | 27,2 |
| 4 | 665,7 (657,9–714,3) | 1.428,9 | 2.102,8 | 12,6 | 25,2 |

Si stimano due operazioni per peso denso. La banda logica conta pesi, bias, una
lettura e una scrittura delle attivazioni per tick. La copia sequenziale separata
di 64 MiB ripetuta dieci volte ha dato 24,45 GB/s di mediana contando lettura e
scrittura. Nessuna delle due misure usa contatori hardware della DRAM. Le cache,
l'overhead della barriera e il carico della macchina incidono sui tempi. Quattro
thread non hanno dato un vantaggio sistematico.

## 09 · Un circuito nel nucleo

### Estrazione e verifica indipendente

Il donatore è [Qwen2.5-0.5B alla revisione fissata](https://huggingface.co/Qwen/Qwen2.5-0.5B/tree/060db6499f32faf8b98477b0a26969ef7d8b9987),
con [licenza Apache 2.0](https://huggingface.co/Qwen/Qwen2.5-0.5B/blob/060db6499f32faf8b98477b0a26969ef7d8b9987/LICENSE).
Si estrae lo strato **12**, contando da zero. [L'importatore](../nucleo/donatore.py)
verifica l'hash SHA-256 della configurazione, dell'intestazione e dei 26.150.656
byte BF16 pertinenti di `model.safetensors`. Mantiene nomi, forme e dati originari
in un file safetensors con metadati di modello, revisione, licenza, operazioni e hash.
Per partire da un checkpoint locale della stessa revisione si può eseguire
`python3 -m nucleo.donatore --da /percorso/del/checkpoint`.

| Tensore sotto `model.layers.12.` | Forma |
|---|---:|
| `post_attention_layernorm.weight` | 896 |
| `mlp.gate_proj.weight` | 4.864 × 896 |
| `mlp.up_proj.weight` | 4.864 × 896 |
| `mlp.down_proj.weight` | 896 × 4.864 |

Il [modulo NumPy](../nucleo/innesto.py) estende i pesi BF16 a FP32, applica RMSNorm
con ε = 10⁻⁶ e poi `down(SiLU(gate(x)) ⊙ up(x))`. Restano esclusi l'attenzione,
il collegamento residuo del transformer e gli altri strati. In C lo stesso calcolo
è [nativo](../nucleo/innesto.c). `make innesto` produce una cache locale FP32
little-endian con le proiezioni del seme 0. Non servono token, un server di
inferenza o un generatore linguistico.

Per la [verifica indipendente](../experiments/verifica_qwen.py) vengono caricati
i tensori anche con safetensors e le classi originali
[Qwen2RMSNorm e Qwen2MLP di Transformers 4.48.3](https://github.com/huggingface/transformers/blob/v4.48.3/src/transformers/models/qwen2/modeling_qwen2.py).
Esempio per un ambiente separato con Python 3.12 e CPU su Linux, dopo `make donatore`.

```sh
python3 -m venv /tmp/adam0-riferimento
/tmp/adam0-riferimento/bin/python -m pip install --index-url https://download.pytorch.org/whl/cpu torch==2.6.0
/tmp/adam0-riferimento/bin/python -m pip install transformers==4.48.3 numpy==1.26.4
HF_HUB_OFFLINE=1 make verifica-donatore PYTHON=/tmp/adam0-riferimento/bin/python
```

Su 96 vettori a sei scale da zero a 10, lo scarto assoluto massimo fra i batch
NumPy e PyTorch 2.6.0 CPU è stato **5,72 × 10⁻⁶**. Il test controlla anche il primo
vettore isolato di ogni batch con `atol=rtol=1e-5`. Un'altra prova confronta le
810 transizioni del registro del processo C con NumPy, a parità di stato di partenza
per ogni singola transizione. L'equivalenza riguarda la funzione estratta. L'uso di
una rappresentazione diversa da quella del transformer può cambiarne il ruolo.

### Punto d'innesto

L'[ospite](../nucleo/ospite.py) esegue le stesse due matrici sparse generate per
Adam0 869–2091–869. In tutte le condizioni si aggiungono tre celle a S e tre ad H.
Il ramo S → H calcola il nuovo registro `z`. H → S lo trasferisce al taglio.
Il ritorno avviene **due tick** dopo la scrittura. Non c'è stato ricorrente privato
nel donatore. Nel profilo di dialogo le tre celle di ciascuno strato fanno già
parte dei pesi e hanno connessioni verso la voce.

```text
c = 2 CPU − 1              r = 2 RAM − 1
x = [c, r, F, z₀, z₁, z₂, 1]
base = 0,8 z + 0,45 [c, r, 0]
z' = tanh(base + MLP(RMSNorm(x A)) B)
```

F vale uno al momento dell'evento. Nel dialogo anche la richiesta di registrare il
corpo apre questa porta. A proietta da 7 a 896, B da 896 a 3. Le tre letture sono
i segni di z per CPU, RAM e concordanza. Un segno positivo nelle prime due indica
un carico superiore al 50%. Nel terzo indica che entrambi erano dallo stesso lato
della soglia. Il valore zero viene letto come falso.

### Cinque condizioni, due protocolli

1. **Ospite.** Solo `tanh(base)` raggiunge il registro. Si calcola anche il ramo
   disconnesso per pareggiare il budget di operazioni del confronto.
2. **Casuale fisso.** Matrici gaussiane con media e deviazione standard ricavate da
   ogni matrice del donatore, scala della norma permutata. Proiezioni casuali.
3. **Qwen fisso.** Stessa architettura e proiezioni iniziali, pesi originali congelati.
4. **Casuale adattato.** Stesso donatore di 2, B calibrata prima del test.
5. **Qwen adattato.** Stesso donatore di 3, B calibrata con gli stessi esempi di 4.

Le proiezioni fisse ricevono soltanto un fattore di scala per portare a 0,6 la
radice della media dei quadrati di ogni uscita sui campioni di calibrazione.
Le proiezioni adattate usano regressione ridge su 512 vettori sintetici indipendenti
dalle prove. Con F = 1 il bersaglio prima della tanh è
`[tanh(4c), tanh(4r), tanh(4c) tanh(4r)]`. Senza evento è `1,4 z`. Si sottrae
`base` prima della regressione. La regolarizzazione vale 10⁻⁴ volte la media della
diagonale della matrice di Gram più 10⁻⁷. Tutte le condizioni eseguono la calibrazione
e quelle fisse ne scartano la parte supervisionata. Il bersaglio incorpora una regola
di memoria scelta dallo sperimentatore. Durante la misura tutti i pesi sono fermi.

Il [protocollo](../experiments/exp09_graft.py) usa 8 semi (0–7), ciascuno con 16
quartetti di segni bilanciati, quindi 512 storie per condizione e protocollo. Ogni
quartetto condivide ampiezze e disturbi. Dallo stesso stato iniziale si applicano
gli stessi stimoli in tutte le condizioni. Un giro vale due tick. La fase pari riceve
gli stimoli, quella dispari carichi neutri, entrambe con DT = 0,05. Il ritardo 0 è la
prima lettura dopo il giro dell'evento. I ritardi 8 e 63 si contano da lì.

- **Standard.** Ampiezze assolute iniziali di c e r tra 0,35 e 0,96. Seguono 12
  disturbi uniformi fra −0,45 e +0,45 e poi carichi neutri.
- **Difficile.** Un evento forte di ampiezza 0,9 e cinque disturbi precedono il
  campione da ricordare. Il nuovo evento è debole, di ampiezza fra 0,02 e 0,35.
  Seguono 12 disturbi nell'intero intervallo [−1, 1] e poi carichi neutri.

### Risultati

Carichi è la media delle due accuratezze binarie. Accordo è l'accuratezza del
terzo neurone. Su entrambi i compiti il riferimento casuale è 50%. Le percentuali
sono medie sugli otto semi. I dati completi per seme sono nei CSV
[standard](risultati/exp09-standard.csv) e [difficile](risultati/exp09-difficile.csv).

| Protocollo | Circuito | Carichi 0 | Carichi 8 | Accordo 8 | Carichi 63 | Accordo 63 |
|---|---|---:|---:|---:|---:|---:|
| Standard | Ospite | 100,0 | 58,0 | 50,0 | 52,3 | 50,0 |
| | Casuale fisso | 68,0 | 52,6 | 43,9 | 52,0 | 43,9 |
| | Qwen fisso | 76,1 | 53,4 | 48,6 | 53,2 | 48,4 |
| | Casuale adattato | 100,0 | 100,0 | 99,8 | 100,0 | 96,9 |
| | Qwen adattato | 100,0 | 100,0 | 99,2 | 100,0 | 90,6 |
| Difficile | Ospite | 60,4 | 50,8 | 50,0 | 50,0 | 50,0 |
| | Casuale fisso | 53,4 | 50,3 | 49,8 | 50,0 | 49,6 |
| | Qwen fisso | 53,6 | 50,8 | 50,2 | 50,5 | 50,0 |
| | Casuale adattato | 96,9 | 95,0 | 68,9 | 94,8 | 68,2 |
| | Qwen adattato | 96,3 | 94,0 | 66,4 | 93,6 | 64,3 |

Nel difficile, a otto giri, la differenza appaiata Qwen adattato meno casuale
adattato è di **−0,98 punti percentuali** sui carichi, da −3,91 a +2,34 fra i semi,
e di −2,54 punti sull'accordo, da −12,50 a +9,38. Gli estremi descrivono gli otto
semi. Non sono intervalli di confidenza. L'esperimento non mostra un vantaggio
ripetibile del preaddestramento. È significativo che lo stesso problema, con
accesso esplicito alla regola, sia risolvibile con [due soli bit](../tests/test_teoria.py).

### Dinamica, risposta a una perturbazione e ablazione

Per ogni coppia con il solo segno iniziale della CPU invertito, Δ è la distanza
euclidea fra i due registri. RMS misura l'ampiezza su tutti i campioni. La variazione
di coda è la media degli incrementi assoluti nelle ultime 32 letture. Per ogni
traiettoria si cerca il periodo più breve fra 1 e 8 sulle ultime quattro ripetizioni,
con tolleranza assoluta 10⁻⁴. Si classifica soltanto la proiezione sui tre neuroni.

| Standard | RMS | Δ al giro 8 | Δ al giro 63 | Variazione di coda | Fissi candidati |
|---|---:|---:|---:|---:|---:|
| Ospite | 0,077 | 0,074 | 0,0000003 | 0,000033 | 100% |
| Casuale fisso | 0,693 | 0,503 | 0,429 | 0,000746 | 87,5% |
| Qwen fisso | 0,687 | 0,416 | 0,281 | 0,024370 | 87,5% |
| Casuale adattato | 0,807 | 2,273 | 2,250 | 0,000137 | 100% |
| Qwen adattato | 0,797 | 2,236 | 2,175 | 0,000015 | 98,2% |

Nei due protocolli non sono emersi cicli candidati di periodo 2–8. Il resto delle
traiettorie è indeterminato. La tanh limita già l'ampiezza del registro. Un punto
quasi costante non certifica un attrattore dell'intera rete. Con i donatori fissi
si osserva anche una distanza persistente fra storie senza un buon recupero del
segno. Conservare una differenza e poterla usare sono proprietà distinte.

Per misurare la causa del ricordo si riparte dallo stesso registro appena scritto.
Si scollega l'MLP ai giri 1–4 e lo si ricollega ai giri 5–8, oppure si scambia una
sola coordinata di z al giro 0 fra due storie appaiate. Le storie hanno la stessa
RAM e CPU di segno opposto. Si misura l'accuratezza sulla **sola CPU originale** al
giro 8. In assenza di altri eventi la ricorrenza del registro dipende solo da z e
dai carichi. Prima degli interventi si verifica che questa riduzione riproduca
esattamente ogni passaggio dell'anello completo fino alla lettura.

| Protocollo | Circuito | Intatto | Pausa 1–4 | Scambio MCPU | Scambio MRAM |
|---|---|---:|---:|---:|---:|
| Standard | Casuale adattato | 100,0% | 92,4% | 0,0% | 100,0% |
| | Qwen adattato | 100,0% | 92,0% | 0,0% | 100,0% |
| Difficile | Casuale adattato | 93,4% | 62,5% | 6,8% | 93,6% |
| | Qwen adattato | 93,2% | 61,7% | 6,6% | 93,2% |

Nel protocollo standard scambiare MCPU inverte la risposta in tutte le storie di
entrambi i donatori adattati. Scambiare MRAM lascia la risposta corretta. Nel
difficile la sospensione costa oltre 30 punti. È una dipendenza causale circoscritta
al registro e alla lettura progettata. Anche il controllo casuale la riproduce.

`make trapianto` salva i riepiloghi in `risultati/{standard,difficile}.csv` e
una traccia compressa per seme e condizione nelle directory omonime.
`carichi[giro, storia, canale]` contiene CPU e RAM. `SH[tick, storia, :]` contiene
dopo ogni tick le tre celle di S seguite dalle tre di H. Per esempio, per leggere
il primo evento della traiettoria pari e il suo ritorno al taglio successivo si può
usare `np.load("risultati/standard/00-qwen_adattato.npz")["SH"][:2, 0]`.

## 10 · Parlare del proprio stato

`make adam0-io` avvia il [processo C](../nucleo/adam0.c) con il profilo
[Io](../nucleo/genera_io.py) e `--sincrono`. Il generatore compila una rete
4.885–11.165–4.885 con 67.348 pesi non nulli.
Il testo entra una lettera alla volta quando attenzione e turno lo consentono.
Le parole intere attivano ipotesi, la rete ne seleziona una per priorità e attiva
la voce. I caratteri del nome e del PID vengono letti dai registri. Il corpo in
tempo reale usa i sensori della macchina se disponibili. Il banco web usa gli stessi
pesi in Python, il PID del server e carichi simulati. Il tempo della pagina avanza
solo quando le si chiede un turno o un intervallo di silenzio.

```text
tu> Chi sei?
adam0> sono adam0, un software. il mio nucleo cognitivo gira in un anello. tu come ti chiami?
tu> Mi chiamo Ada
adam0> piacere, ada.
tu> Come mi chiamo?
adam0> ti chiami ada.
tu> Sei cosciente?
adam0> sono un software. posso descrivere il mio stato. non posso stabilire se provo qualcosa.
```

Il nome è una sola parola di al massimo 16 lettere. «Dimentica il mio nome» lo
cancella dal registro. «Qual è il tuo PID?», «Hai dormito?», «E ora?», «Ripeti»,
«Sensori» e «Come funzioni?» sono altri esempi. La grammatica si basa su
combinazioni di parole e su un contesto limitato. Può fraintendere una negazione,
una parafrasi o una domanda che contiene più argomenti.

### Separare l'azione dalla coincidenza

Il processo fornisce il PID come cifre e collega un bit emesso dalla rete a un
ingresso di ritorno. Il tipo di collegamento rimane ignoto alla rete. Il nucleo
confronta il bit previsto con il ritorno. Quattro conferme consecutive e la
presenza del segnale di processo permettono di accendere `VERIFICATO`. Un errore
azzera le conferme. «Verifica il segnale» riferisce questa lettura passiva.

| Comando | Comportamento del mondo |
|---|---|
| `/ritorno diretto` | Restituisce il bit emesso |
| `/ritorno muto` | Restituisce sempre zero |
| `/ritorno invertito` | Restituisce il complemento |
| `/ritorno replica` | Si allinea una volta e prosegue alternando senza osservare altre azioni |

Il [copione di prova](../experiments/exp10_self.py) confronta diretto e replica
in 32 coppie con istanti diversi e tre formulazioni della richiesta. Inizialmente
la replica inganna la rete, che classifica correttamente solo **32/64** situazioni.
«Fai una prova» trattiene il bit per un giro e poi riprende il ritmo. La replica
non segue questa variazione. Dopo l'intervento il nucleo classifica correttamente
**64/64** situazioni. Sono casi deterministici del protocollo. Una sorgente che
copiasse anche le variazioni resterebbe indistinguibile con questo test.

Senza richieste, con il ritorno coerente e il nucleo libero, l'iniziativa dopo
circa 15 secondi di quiete avvia una prova se non ne è ancora stata fatta una.
Si verifica anche a 10, 20 e 32 giri al secondo simulati. Con un filo già incoerente
il nucleo si astiene. In un'altra prova il mondo ripristina il filo diretto a 28
secondi e il primo messaggio umano arriva a 35 secondi. Adam0 distingue il presente
dal ricordo del fallimento sulla replica.

```text
tu> Verifica il segnale
adam0> il segnale che emetto torna come previsto.
tu> Che cosa hai scoperto?
adam0> all'ultima prova il ritorno non ha seguito il mio cambio di ritmo.
```

### Corpo e continuità del processo

`make adam0-io-qwen` aggiunge il donatore con B calibrata e seme 0. Per riprodurre
la prova sul corpo, impartire le righe seguenti aspettando la fine di ogni risposta.

```text
/corpo 0.80 0.23
Ricorda il carico
/corpo 0.19 0.80
Com'era la CPU?
E la CPU ora?
Com'era la RAM?
E la RAM ora?
/innesto off
Com'era la CPU?
/innesto on
Com'era la CPU?
/corpo vero
```

Il processo riporta CPU alta e RAM bassa per il campione, l'opposto per la lettura
attuale. Se il valore assoluto del registro non supera 0,25 la voce si astiene. Lo
scollegamento lascia evolvere la parte di base e invalida il campione per la voce.
Ricollegando l'innesto serve una nuova registrazione. Il MLP è chiamato sullo
stato numerico a ogni tick e non riceve le parole del dialogo.

Con `/dormi` si salvano S e H nel formato `ADAM0-STATO 2`. Le code esterne e la
configurazione del mondo non fanno parte del salvataggio. I file
`nucleo/stato/io.stato` e `nucleo/stato/io-qwen.stato` restano separati da
`adam0.stato` del profilo originale e possono contenere dati della conversazione.
Le prove automatiche usano directory temporanee. Se il formato o le dimensioni
sono incompatibili il programma si ferma senza sovrascrivere il file. Per una prova
separata si può scegliere un altro percorso con `--stato`.

Al risveglio il test controlla il nome memorizzato e confronta le cifre pronunciate
con i PID di **entrambi** i processi. «Il tuo primo PID?» legge il registro acquisito
alla nascita. «Sei lo stesso processo?» confronta le cifre presenti con quelle
originarie e riferisce se sono cambiate. Si confronta sempre col primo PID, anche
dopo più risvegli. Un PID uguale da solo non prova l'identità di un processo, perché
il sistema può riutilizzarlo.

Il segnale esterno `RIPRESO` alimenta la risposta «Hai dormito?». Il confronto dei
PID si può verificare separatamente. Nel [test del banco](../tests/test_laboratorio.py)
si mantiene `RIPRESO` a zero e si modifica solo il sensore PID. Partendo da 1900, il
nucleo riconosce 19, 1901 e 19000 come diversi e continua a leggere 1900 dal primo
registro. La correttezza dell'inferenza dipende dalla veridicità del sensore.

Con `--traccia` il processo stampa i neuroni principali di S prima del calcolo,
I dopo il primo tick e T dopo il secondo. Le [prove](../tests/test_dialogo.py)
controllano anche la continuità dello stato nascosto.
