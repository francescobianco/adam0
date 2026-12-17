# adam0

Ricerca sulla topologia delle reti neurali chiuse ad anello. L'uscita torna all'ingresso
e si studia nel tempo la dinamica a pesi fissi. Nell'esperimento 09 si confrontano anche
interfacce calibrate prima della prova e poi congelate.

Assunto della missione: le reti chiuse non si addestrano con i metodi classici del machine
learning, ma con coding agent e LLM. Gli agenti progettano e modificano i pesi in modo
mirato e conducono esperimenti di scoperta automatica. Riferimenti e ragionamento in
[ACKNOWLEDGMENTS.md](ACKNOWLEDGMENTS.md).

Postulato: Adam0 si occupa solo di applicazioni in cui l'input **sovrascrive** i neuroni su
cui viene scritto. Le reti in cui l'input si somma allo stato sono fuori dal suo campo.

## Prova il dialogo di Adam0

Avvia `make adam0-io` nel terminale, oppure `make start` e apri il
[banco 10](http://127.0.0.1:8000/#10). Prova «Chi sei?», «Mi chiamo Ada», «Qual è il tuo
PID?» e «Come mi chiamo?». Nel terminale `/aiuto` elenca i comandi e `/dormi` salva la
memoria. Al riavvio chiedi «Il tuo primo PID?» e «Sei lo stesso processo?».
Il profilo originale resta disponibile con `make adam0`.

Per una prova più interessante, parti con una memoria nuova e seleziona la **replica**
(`/ritorno replica` nel terminale). Chiedi «Verifica il segnale». Aspetta in silenzio
o premi «Lascia 16 s di silenzio» nel banco. Il nucleo cambia il ritmo per mettere alla
prova il ritorno. Ricollega il filo diretto e chiedi «Che cosa hai scoperto?».

Il dialogo ha un lessico italiano limitato e frasi progettate nei pesi. Il nome, il PID
e l'esito della prova dipendono dallo stato. Queste capacità si possono verificare,
mentre la sentienza resta una domanda aperta.

[Misure e istruzioni degli esperimenti 08–10](docs/esperimenti-08-10.md) ·
[Valutazione critica della teoria delle reti chiuse](docs/critica-reti-chiuse.md)

## Banco degli esperimenti (pagina web)

`make start` avvia un server locale su http://127.0.0.1:8000 e apre la pagina nel browser
(`make serve` non apre il browser, `PORT=9000 make start` cambia porta). Serve solo Python
con numpy e scipy.

Ogni esperimento è un **banco di laboratorio**: componenti con pin collegati da fili, come
negli emulatori di circuiti. Fili blu = dati, gialli = clock, verdi = uscita, tratteggiati =
sonda.

- **In testa**: badge troncabile o perpetua, con o senza memoria, e la barra della teoria
  della mente (eco, ingresso puro, memoria visibile e latente, indici ι, ω, σ, μ).
- **Componenti di ingresso**: generatore di pesi, generatore di labirinti, maschera di
  scrittura, tastiera numerica.
- **Rete chiusa**: le regioni dello strato di taglio, ciascuna col suo ruolo (scritta,
  letta, memoria latente) e il valore attuale.
- **Clock dell'anello**: un colpo = un giro (Step, Esegui, velocità; tasti → e spazio).
- **Uscite e strumenti**: oscilloscopio, display del labirinto, nastro delle frecce, luce,
  registro della memoria, analizzatore logico con le regole dei neuroni nascosti accesi.
- **Monitor seriale** in basso: racconta cosa succede a ogni input e a ogni evento.

Il server esegue le reti degli esperimenti. Dal banco 08 il clock avanza di un singolo
strato per tick. Il banco 09 mostra anche le misure salvate su otto semi. Il banco 10
conserva la memoria nella scheda fino a quando si cambia esperimento o si ricarica.

## Esperimento 01 — rete 2-3-2, chiusura diretta vs incrociata

`python3 experiments/exp01_loop_232.py`

- **A, esatto:** `W2' = S·W2`, `b2' = S·b2` (si scambiano le righe dello strato d'uscita).
  La rete incrociata ha gli stessi ingressi e gli stessi neuroni nascosti a ogni iterazione,
  con O1 e O2 scambiati.
- **B, esatto:** `W1' = W1·S` (si scambiano le colonne dello strato d'ingresso). Uscite
  identiche neurone per neurone, ma l'input iniziale va dato scambiato.
- **C, stretto (stesso input, stessi O1 e O2).** Si cercano numericamente pesi W' tali
  che `g(x0) = y0` e `g(S·y_{t-1}) = y_t`. Un [controesempio esatto](docs/critica-reti-chiuse.md)
  dimostra che per alcune orbite le due condizioni sono incompatibili.

## Esperimento 02 — versione stretta con esponente di Lyapunov positivo

`python3 experiments/exp02_strict_chaotic.py`

Si selezionano le orbite con esponente di Lyapunov stimato > 0,02, circa l'1% del
campione con pesi ~ N(0,3). Anche un ciclo instabile può superare la soglia.
Con 20 o più punti dell'orbita l'errore a un passo si ferma intorno a 1e-4 (mediana) e la
traiettoria incrociata resta vicina alla diretta solo per circa 10 iterazioni.

I pesi B (`W1·S`) riproducono tutte le transizioni successive (errore 1e-16) e
possono sbagliare `g(x0)`. In queste prove la ricerca numerica con 17 parametri
lascia uno scarto residuo che la dinamica può amplificare.

## Esperimento 03 — dove si taglia l'anello è arbitrario

`python3 experiments/exp03_cut_point.py`

Nella 2-3-2 chiusa lo strato d'ingresso è solo una copia dell'uscita. L'anello vero ha due
gruppi di neuroni, O (2) e H (3), e la rete che vediamo dipende da dove lo tagliamo:

- **tagliato su O** è la 2-3-2 degli esperimenti precedenti;
- **tagliato su H** è una 3-2-3 con **gli stessi pesi**: primo strato `W2, b2`, secondo
  strato `W1, b1`.

Con lo stato iniziale corrispondente, `h0 = tanh(W1·x0 + b1)`, la 3-2-3 produce esattamente
la serie dei nascosti della 2-3-2. Il suo strato nascosto ripercorre la serie degli output.
Su 2000 reti casuali (10 sopra la soglia dell'esperimento 02) e 300 passi l'errore è **esattamente 0**: i calcoli sono
gli stessi, letti in un altro punto.

Cosa è arbitrario in una rete chiusa, e a quali condizioni:

| Scelta | Pesi equivalenti |
|---|---|
| come si chiude l'anello (diretta o incrociata) | esatti, a meno di permutazione (esp. 01) |
| quale neurone di uno strato chiamo O1 e quale O2 | esatti, a meno di permutazione |
| quale strato chiamo input e quale output | esatti, **gli stessi pesi** (esp. 03) |

Limite: un neurone singolo non è un taglio, perché il segnale passa anche dagli altri
neuroni dello stesso strato. Leggere un solo neurone è un'osservazione dell'anello.
Per ricostruire la dinamica dai suoi ritardi occorre verificare le
[ipotesi sull'osservazione](docs/critica-reti-chiuse.md). Scrivere in un solo neurone
restringe gli stati di partenza raggiungibili.

## Esperimento 04 — una rete chiusa che racconta l'uscita da un labirinto

`python3 experiments/exp04_maze.py` (aggiungi `--show` per vedere il racconto passo per passo)

Applicazione **troncabile**. L'input istantaneo è la foto 8×8 di un labirinto (pixel neri =
muro). Il prodotto è la sequenza delle direzioni, che si tronca quando si accende il neurone
di STOP. I pesi **non sono addestrati**: sono costruiti per ragionamento e fanno eseguire
alla rete la regola della mano destra sul muro.

- Anello di percettroni 0/1, rete 138-957-138, 7523 pesi non nulli.
- Lo stato che gira contiene tutto: il labirinto ricopiato a ogni giro, la posizione, la
  direzione in cui la rete guarda, il passo fatto, lo STOP e un neurone narratore.
- Per il principio dell'esperimento 03 si monitorano solo 4 neuroni (la direzione del passo)
  oppure un solo neurone narratore: 1–4 = N, E, S, O, e 0 = silenzio.
- Su 2000 labirinti casuali senza anelli la rete esce in 2000/2000 casi, con la stessa
  sequenza di un risolutore classico. Dopo lo STOP lo stato resta fermo: il racconto è il
  transitorio, il silenzio è un punto fisso.
- Il percorso non è il più corto: in mediana è 2,9 volte più lungo, perché la mano destra
  esplora anche i vicoli ciechi.

## Esperimento 05 — labirinto con chiave: input successivi e memoria

`python3 experiments/exp05_maze_key.py`

Come l'esperimento 04, ma l'uscita si apre solo se la rete ha raccolto la chiave. Arrivano
due input in successione, e ogni input **sovrascrive** i neuroni su cui viene scritto:

1. labirinto A con la chiave: la rete la raccoglie, esce, STOP;
2. labirinto B senza chiave: la rete esce solo se ricorda di avere la chiave.

Rete chiusa 203-1094-203, pesi costruiti. Il neurone CHIAVE è un interruttore che si
autosostiene: una volta acceso resta acceso finché nessun input lo sovrascrive. Per il
secondo input si provano tre configurazioni:

| Configurazione | Cosa scrive l'input 2 | Memoria | Esito su 1000 coppie |
|---|---|---|---|
| C0 reset completo | tutto | 0% | non esce mai: ha dimenticato la chiave |
| C1 ricorda la chiave | tutto tranne CHIAVE | 0,5% (1 neurone) | esce sempre |
| C2 ricorda troppo | solo la foto | 37% | STOP immediato senza muoversi: crede di essere ancora all'uscita di A |

Il racconto dell'input 1 coincide con un risolutore classico in 1000/1000 casi. La
memoria utile non si misura in quantità ma nella scelta di *quali* neuroni lasciare liberi:
un solo neurone basta, un terzo dello stato fa danni.

## Esperimento 06 — memoria dei numeri

`python3 experiments/exp06_number_memory.py`

Un umano digita cifre da 0 a 9. A ogni input la rete accende una luce: **rossa** se la cifra
era tra gli ultimi 3 input, **gialla** se tra gli ultimi 10, **verde** se nuova o più
vecchia di 10. La luce parte piena e sfuma di un livello a ogni giro dell'anello: ogni input
produce un racconto troncabile, poi la rete tace.

- Rete chiusa 124-323-124 di percettroni, pesi costruiti.
- L'input sovrascrive solo la cifra (10 neuroni) e il flag di nuovo input (1 neurone).
  Il resto, il 91% dello stato, è memoria.
- La memoria vera è un registro 10×10 (cifra × quanti input fa), **latente**: nessuno lo
  legge direttamente. A ogni input scorre di una colonna e la colonna 10 si dimentica.
- La luce (colore e luminosità) è **memoria visibile**: è letta e sopravvive agli input finché
  non si spegne.
- Su 5000 input casuali, con giri di attesa casuali tra un input e l'altro, il colore è
  corretto in 5000/5000 casi.

## Esperimento 07 — sinusoide a 2 Hz indipendente dal clock

`python3 experiments/exp07_sine_clock.py` · studio: [docs/studio-invarianza-clock.md](docs/studio-invarianza-clock.md)

Applicazione **perpetua**. Tre generatori girano sullo stesso clock:

- **ingenuo**: ruota di un angolo fisso a ogni giro. È a 2 Hz solo alla velocità per cui è
  tarato (20 giri/s): a 10 giri/s va a 1 Hz, a 50 giri/s a 5 Hz;
- **con tempo**: rete 3-326-3. Un cronometro riscrive a ogni giro il neurone DT con il tempo
  reale trascorso (input **continuo**). La rete accumula una fase `φ + 2·DT` e ne legge il
  seno. Resta a **2,00 Hz** da 5 a 200 giri/s, anche con il periodo del clock che varia del
  ±30%. L'errore massimo, 1,2·10⁻³, viene solo dall'interpolazione del seno;
- **senza memoria**: rete 2-3900-2, un riflesso puro. Il cronometro le scrive il tempo
  **assoluto** T e la rete calcola il seno dal solo input del giro. È esatta quanto la rete
  con memoria, ma copre solo 30 s (circa 130 neuroni al secondo) e poi tace. La memoria non
  è sparita: è passata al cronometro, che somma i DT per dare T.

Sotto i 4 giri/s (limite di Nyquist) i campioni sono ancora esatti, ma chi li guarda vede
un'onda alias. Il clock limita ciò che si osserva, non la correttezza della rete. Lo studio
spiega cosa serve a una rete per essere indipendente dal mezzo che la fa girare: ricevere il
tempo, comporre i passi come un flusso continuo e tenere lo stato in coordinate in cui il
tempo si somma. La [nota critica](docs/critica-reti-chiuse.md) discute quali condizioni
si generalizzano ad altre dinamiche.

## Esperimenti 08–10 — clock sincrono, trapianto e modello di sé

| Comando | Cosa si verifica |
|---|---|
| `make sincrono` | Latenza, ordine, rotazione, confronto con il giro sequenziale e comunicazione tra fasi |
| `make benchmark` | Tempi e banda con uno, due e quattro thread CPU |
| `make donatore` | Scarica e verifica solo il blocco MLP 12 e la norma di Qwen2.5-0.5B, circa 25 MiB |
| `make trapianto` | Confronta cinque condizioni su due protocolli dopo l'estrazione del blocco |
| `make dialogo` | Esegue il processo C con un copione, un risveglio e 64 prove di riconoscimento del ritorno |
| `make dialogo-qwen` | Aggiunge la memoria dei carichi e la prova di scollegamento |
| `make adam0-io-qwen` | Dialogo dal vivo con il circuito già estratto, in una memoria separata |
| `make prova` | Verifica il nucleo originale e i nuovi esperimenti, saltando i test del donatore se assente |

Il blocco di Qwen entra nel circuito ricorrente della memoria del corpo. La voce
resta quella dell'anello. Nel protocollo difficile, dopo otto giri, l'accuratezza sui
carichi è 94,0% con Qwen e 95,0% con il controllo casuale, entrambi con interfaccia
adattata. Qui il preaddestramento non mostra un vantaggio.

## Esperimento 11 — quando due impulsi possono incontrarsi

`make incontro` · [documento completo](docs/esperimento-11.md)

Due bit sovrascrivono a distanza di d tick l'unico neurone di A. Una sonda deve dire se
sono uguali. Dalla sola topologia si calcola il primo tick in cui la sonda può dipendere
da entrambi. Prima di quel tick qualunque lettura indovina esattamente 2 casi su 4. Dopo,
una rete con tutti i pesi uguali a 1 arriva a 4 su 4 con margine almeno 2.

Su 740 configurazioni, con L da 2 a 6, ogni posizione di un arco aggiuntivo e sonde
su una o due fasi, 186 588 letture confermano la previsione senza eccezioni. In un
anello semplice una sonda sulla sola A non vede mai i due bit insieme. Con un arco
aggiuntivo l'incontro in A avviene se e solo se d è multiplo del periodo del grafo.

## Esperimento 12 — un lettore innestato per le parafrasi

`make lettore parafrasi` · [documento completo](docs/esperimenti-12-13.md)

Embedding e strati 0–3 di Qwen2.5-0.5B, senza gradiente, come lettore a prototipi delle
18 intenzioni del profilo Io. Sulle parafrasi nuove riconosce il 71,1%, i trigrammi di
lettere il 74,4%, la stessa architettura casuale il 58,9%, il nucleo attuale il 52,2%.
Il criterio fissato prima (80% e 10 punti di vantaggio) non è raggiunto: esito negativo.

## Esperimento 13 — macchie

`make macchie` · [documento completo](docs/esperimenti-12-13.md#13--macchie)

Una macchia è un disco di pesi alterati con raggio e magnitudo, applicato a una copia
del modello congelato. Il processo C riceve solo il file di pesi. Prima mappa su 432
prove: le connessioni nuove fanno molto più danno delle alterazioni dei pesi esistenti,
molte macchie piccole più di poche larghe, e la voce cambia sopra una magnitudo fra
10⁻⁶ e 10⁻³.
Una macchia puntiforme alla volta (`make dove`, 6.000 prove) mostra dove agiscono: sui pesi
esistenti nel nastro che scandisce la voce e nel suo clock `TICK`, sulle connessioni nuove
quando partono da unità sempre attive come il battito.
Classificando le frasi alterate (`make cosa`): sui pesi esistenti la voce soprattutto si
zittisce (55% delle differenze), sulle connessioni nuove esce testo corrotto (48%).

## Esperimento 14 — piccole reti innestate e macchie di confine

`make innesti` · [documento completo](docs/esperimento-14.md)

Un orologio, un rilevatore del carico massimo e un contatore di eventi si innestano in
una copia del nucleo congelato: l'ospite resta identico e i moduli seguono esattamente
le loro regole. Macchie casuali sulla zona dell'innesto creano accoppiamento, ma la
coesione utile (ascolto e influenza senza danni) compare solo in 7 prove su 420.

## Teoria delle configurazioni d'anello

[docs/teoria-configurazioni-anello.md](docs/teoria-configurazioni-anello.md) classifica le
applicazioni delle reti chiuse in base a quali neuroni dello strato di taglio si scrivono,
quali si leggono e quali restano liberi (memoria). Si affianca alla distinzione tra
applicazioni troncabili e perpetue. Le reti ad anello chiuso, insieme a questo quadro,
formano quella che in Adam0 chiamiamo **teoria della mente**. Il nome è una libertà
letteraria, non una tesi sulla mente umana. La sezione 7 distingue gli input **continui**,
riscritti a ogni giro, da quelli **a richiesta**, scritti solo quando arriva un evento.

## Il nucleo cognitivo: Adam0 come processo

`make adam0` · `make adam0-prova` · progetto: [ADAM0.md](ADAM0.md)

In `nucleo/` c'è Adam0 come processo vivo, in C, e ci si può parlare. Il programma carica
una rete chiusa da un file di pesi in testo e la fa girare per sempre sul clock reale:

- a ogni giro scrive gli **ingressi continui**: il tempo trascorso, un senso del mondo e il
  **corpo**, cioè il carico di CPU, RAM e GPU della macchina, campionato una volta al
  secondo per non pesare;
- scrive gli **ingressi a richiesta** solo se l'**attenzione**, un'uscita della rete stessa,
  tiene aperta la porta. Sono gli eventi e i messaggi che scrivi, una lettera per giro;
- legge le **uscite continue**: azione, battito, umore e una **voce**, una lettera alla
  volta a 12 lettere al secondo reali.

Sul terminale apre un'interfaccia: la conversazione in alto, la barra di stato in fondo, il
prompt sopra la barra. La rete, 869-2091-869, è un **automa che parla**. Riconosce poche parole e
risponde con frasi scritte nei pesi. Se non capisce ripete l'ultima parola come domanda, e
parla anche da sé quando si concentra, si riapre, si annoia o sente la macchina sotto
sforzo. Quando lo si ferma si
addormenta salvando la memoria, e al riavvio si risveglia da lì. Ogni regola e ogni
risposta sono verificate dalla prova.

## Da fare

- Esperimento 04, versione a onda: la rete prima "pensa" in silenzio propagando un'onda
  dall'uscita, poi racconta il percorso più corto.
- **Le reti profonde sono blocchi ripetuti?** Prendere piccole reti profonde già addestrate
  (per esempio una ResNet o un piccolo transformer) e misurare quanto gli strati consecutivi
  somigliano a ripetizioni dello stesso blocco, a meno delle simmetrie di permutazione. È il
  test della tesi principale di Adam0 nella sua forma misurabile: "le reti profonde
  addestrate sono vicine a reti chiuse con pochi blocchi ripetuti".
- **Nucleo cognitivo v0**: la creatura nel labirinto descritta in [ADAM0.md](ADAM0.md),
  costruita sul perimetro di `nucleo/`.
- **Micro-tagli, tagli multipli e sonde.** L'anello come struttura fissa e viva, toccata in
  più punti: micro-tagli in lettura (sonde, non disturbano) e in scrittura (sovrascrivono
  dentro l'anello). Da scrivere nella teoria: clock a giro intero e clock a strato,
  equivalenza col taglio unico, proposizione della strozzatura della memoria (la memoria è
  limitata dalla sezione più stretta non scritta). L'esperimento 08 realizza il clock a
  strato sulla 5-10-10-10-5. Resta da caratterizzare quali interventi intercettano tutte
  le fasi e quando una sonda permette di ricostruirne lo stato.
