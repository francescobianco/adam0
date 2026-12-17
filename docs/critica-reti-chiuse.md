# Dove regge la teoria delle reti chiuse e come metterla alla prova

**La mia valutazione.** La parte più promettente di Adam0 è la possibilità di prevedere
che cosa una rete dimenticherà quando interveniamo su alcuni neuroni a un certo istante.
È una domanda più precisa di «quanta memoria ha questa rete?» e consente di costruire
esperimenti in cui si conosce la risposta giusta. L'esperimento 05 lo mostra bene. Una
chiave conservata vale più di un intero labirinto che si voleva dimenticare.

La [Teoria delle configurazioni d'anello](teoria-configurazioni-anello.md) (TCA) offre già
un buon linguaggio per descrivere le porte di una rete. Per passare da una classificazione
a una teoria predittiva le aggiungerei tre cose, **lo stato completo al tick, il protocollo
d'intervento e la quantità che l'osservatore deve saper ricostruire**. Senza queste
specifiche due sistemi con la stessa scheda TCA possono dare risultati opposti.

Le prove brevi di questa nota sono in [test_teoria.py](../tests/test_teoria.py).
Si eseguono dalla radice con `python3 -m unittest discover -s tests -p test_teoria.py -v`.
Le misure degli esperimenti 08–10 sono nel [quaderno di laboratorio](esperimenti-08-10.md).

## 1. Il clock cambia il significato di «azzerare»

Le proposizioni P1 e P6 funzionano per il giro sequenziale quando il taglio contiene
**tutto** lo stato che può passare al giro successivo. Nel clock sincrono ogni strato
conserva invece le proprie attivazioni. Bastano due neuroni identità per vedere la
differenza. A ogni tick si scambiano il valore, secondo `(A, B) ↦ (B, A)`.

| Istante | Storia positiva | Storia negativa |
|---|---|---|
| Prima dell'intervento | (7, 1) | (7, −1) |
| Si sovrascrive tutto A con zero | (0, 1) | (0, −1) |
| Un tick dopo | (1, 0) | (−1, 0) |
| Due tick dopo | (0, 1) | (0, −1) |

Chi guarda A solo ogni due tick dichiara il reset riuscito. Chi lo guarda anche ai tick
dispari sa ancora quale storia è avvenuta. Entrambi possono riprodurre le proprie misure.
Anche P8 ha bisogno di precisare quando si legge e quanti tick dura il transitorio iniziale.

Propongo questa formulazione. Sia `X_t` la concatenazione degli stati persistenti,
`M_t` una maschera diagonale binaria che vale uno dove il mondo scrive e `u_t` lo stimolo.
Al confine del tick si esegue

```text
Z_t     = (I − M_t) X_t + M_t u_t
X_{t+1} = F(Z_t)
y_{t+1} = R(X_{t+1})
```

Le due parti della prima riga hanno supporto disgiunto. Ogni scrittura sostituisce il
valore precedente. Si dichiara anche chi sceglie la maschera. In Adam0 l'attenzione dipende
dalla storia, quindi due richieste uguali possono entrare in momenti diversi. Per studiare
la sola memoria interna conviene imporre lo stesso calendario di scritture e poi ripetere
la misura lasciando libera l'attenzione. Anche la coda esterna va tenuta sotto controllo.

Dopo un intervento c'è **reset dello stato** se ogni coppia di storie ammissibili arriva
allo stesso stato completo. C'è **reset osservabile** su un orizzonte se, a parità di
stimoli futuri, le letture concordano su quell'orizzonte. La prima proprietà implica
la seconda in un sistema deterministico. La tabella mostra perché l'inversa può fallire.

Un test strutturale utile consiste nello srotolare i tick e tagliare gli archi entranti
nei neuroni sovrascritti. Se nessun cammino dal passato arriva alla lettura, quel passato
non può influenzarla. Se un cammino resta, bisogna ancora misurare l'effetto dei pesi.
Un singolo taglio stretto limita il flusso che lo attraversa **per passaggio**. Per
ottenere un limite sull'intera memoria occorre intercettare anche le altre fasi in volo.

## 2. Il valore di μ dipende da ciò che si conta

Per P2–P4 userei μ come frazione di coordinate risparmiate dalla singola scrittura.
Una rete di due neuroni riceve `x` e rende visibile `y`. Le mappe
`(x,y) ↦ (0,x)` e `(x,y) ↦ (0,x+y)` hanno entrambe μ = 1/2. Dopo gli ingressi
1 e 0, la prima restituisce 0, la seconda 1. Si può perfino aumentare μ aggiungendo
neuroni isolati senza migliorare il ricordo di un solo evento.

Con una maschera fissata, un medesimo nuovo input e `k` coordinate risparmiate, ciascuna
con al massimo `q` livelli, possono sopravvivere al più `q^k` stati distinti, quindi
`k log₂ q` bit. La precisione e il rumore vanno dichiarati. Un conteggio di numeri reali
a precisione illimitata non fornisce da solo un limite in bit.

Misurerei tre cose separatamente.

- **Traccia interna.** Con due storie appaiate, quanto distano gli stati dopo 1, 8, 64 giri?
- **Informazione leggibile.** Una sonda fissata su esempi separati recupera il vecchio
  segnale su dati nuovi? Confrontarla con etichette mescolate e con la frequenza di base.
- **Utilità causale.** Se sostituisco soltanto quel registro con quello dell'altra storia,
  cambia la decisione nel verso previsto? Ripetere con una regione casuale di pari dimensione.

[Dambre e colleghi](https://pubmed.ncbi.nlm.nih.gov/22816038/) propongono misure di
capacità riferite a funzioni degli ingressi e a una classe di letture. È un riferimento
utile per dare un significato operativo alla memoria effettiva.

## 3. Che cosa dimostrano davvero tagli e permutazioni

La simmetria dell'esperimento 01 è preziosa. Per P5 va precisato che la permutazione
trasporta anche stato iniziale, maschere, collegamenti e ordine delle letture. Le stesse
quattro frazioni da sole sono insufficienti a confrontare due reti arbitrarie.

Nell'esperimento 03, con `f: A → B` e `g: B → A`, si ha
`f ∘ (g ∘ f) = (f ∘ g) ∘ f`. Questa identità mette in corrispondenza traiettorie
inizializzate coerentemente. Se `f(x,y)=x`, due punti distinti possono però diventare
lo stesso punto. Per parlare di coniugio serve una corrispondenza invertibile sul dominio
studiato. Per un ingresso successivo bisogna verificare separatamente che la nuova
scrittura si possa trasportare sull'altro taglio.

La stessa cautela vale per le sonde. In `(x,y) ↦ (x,−y)`, leggere solo x produce una
traccia costante anche quando il sistema ha periodo due. Il [teorema di Takens](https://www.crcv.ucf.edu/gauss/info/Takens.pdf)
riguarda osservazioni generiche e ipotesi di regolarità. Una sonda scelta su un singolo
neurone a soglia non soddisfa automaticamente quelle ipotesi.

### Un controesempio esatto alla versione stretta dell'esperimento 01

Si può fare un passo oltre il fallimento di un ottimizzatore. Prendiamo la 2-3-2 con
tanh, bias nulli, `a = 1/2`, `k = atanh(a)/tanh(a)` e `x₀ = (a,−a)`.

```text
     ⎡ 1  0 ⎤          ⎡ −k   0   2 ⎤
W₁ = ⎢ 0  1 ⎥     W₂ = ⎣  0  −k   2 ⎦
     ⎣ 1  1 ⎦
```

Il terzo nascosto è nullo sui due punti dell'orbita. Per costruzione la mappa diretta
produce `y₀ = −x₀` e `y₁ = x₀`. Sia S lo scambio delle due coordinate. La mappa
incrociata G dovrebbe soddisfare contemporaneamente

```text
G(x₀)    = −x₀
G(S y₀)  =  x₀
```

Ma `S y₀ = x₀`. Lo stesso ingresso dovrebbe dare due uscite diverse. È impossibile
per qualunque G deterministica con quel solo ingresso. Questo esclude una soluzione
**universale** in versione stretta. Per singole reti la soluzione può esistere, per
esempio se l'orbita resta sulla diagonale.

C'è una seconda lezione per l'esperimento 02. Sull'orbita di periodo due il Jacobiano
lungo (1,1) ha autovalore `(1−a²)(4−k(1−tanh²(a))) ≈ 2,299`. Lo stimatore del progetto
dà un esponente di circa **+0,832**, ben sopra la soglia +0,02. L'orbita osservata è
periodica e instabile nella direzione trasversale. La soglia seleziona espansione locale
lungo un'orbita e da sola non certifica un attrattore caotico. Aggiungerei un controllo
dei periodi, più condizioni iniziali vicine e una verifica a precisione crescente.

## 4. Il tempo reale richiede una specifica del mondo

P7 e P9 sono convincenti se la rete deve seguire un tempo fisico sconosciuto. La durata
di un giro non è ricavabile da una sequenza identica di stati discreti. Tuttavia anche
un evento a richiesta può contenere un timestamp. Va distinta la disponibilità di
informazioni temporali dalla frequenza con cui sono scritte. Un cambio di frequenza
può conservare la fase senza memoria interna se il mondo restituisce anche la fase.
In quel caso il mondo ha assunto parte del lavoro.

Di P10 terrei la proprietà di composizione dello [studio sul clock](studio-invarianza-clock.md).
Richiederei `Φ₀ = id` e `Φ_b(Φ_a(x)) = Φ_{a+b}(x)` sul dominio raggiungibile, a stimolo
costante e senza interventi intermedi. Per `x ≥ 0` il conto alla rovescia
`Φ_t(x)=ReLU(x−t)` la soddisfa esattamente. A tempo positivo comprime un intervallo
intero nello zero. Nessun cambio globale invertibile di coordinate lo rende una pura
traslazione, perché le traslazioni sono iniettive. La fase dell'esperimento 07 è una
costruzione sufficiente, la necessità generale richiede altre ipotesi. Conta anche la
classe di attivazioni. Basta ammettere il quadrato per poter realizzare un prodotto
esatto con `xy = ((x+y)²−(x−y)²)/4`.

## 5. Dove cercherei il contributo originale di Adam0

**Simultaneità.** In un anello semplice con L strati deterministici, dopo L tick ogni
strato ha applicato al proprio stato iniziale una composizione completa. Le L storie si
intercalano. Senza un altro arco o una memoria locale non si scambiano informazione.
Per isolare questo effetto ho aggiunto all'[esperimento 08](../experiments/exp08_sync.py)
una prova su due bit indipendenti scritti in A in due tick consecutivi. Al quarto tick
si legge solo A. Al secondo tick C conosce il primo bit e B il secondo. Nell'anello
semplice il secondo bit non può influenzare la risposta in tempo. Su tutte le quattro
coppie, qualunque lettura deterministica della sola prima fase indovina l'accordo in
**2 casi su 4**. Con un arco da B a D, D può confrontarli al terzo tick e trasferire
il risultato in A al quarto. Si passa davvero da **2/4 a 4/4** in tutti i 24 ordini di
calcolo. La funzione di confronto è progettata a mano. Il risultato interessante è
il limite imposto dal percorso del segnale. Una sonda che leggesse insieme due fasi
potrebbe aggirarlo.

**Trapianto.** Nel protocollo difficile dell'esperimento 09, a otto giri, Qwen adattato
ricorda il 94,0% dei segni e il casuale adattato il 95,0%. Il test non isola un beneficio
del preaddestramento. Con la specifica nota bastano addirittura due bit scritti
all'evento per risolvere esattamente entrambi i compiti. È un controllo logico con
accesso privilegiato alla regola. Proverei poi segnali nello spazio originale del
donatore, pochi esempi di calibrazione e un compito nuovo a interfaccia congelata.
Fisserei prima una soglia di successo e confronterei anche un'interfaccia senza MLP.

**Profondità.** [Liao e Poggio](https://arxiv.org/abs/1604.03640) mostrano il rapporto
tra ricorrenza e reti residue con pesi condivisi. La tesi interessante di Adam0 riguarda
invece blocchi addestrati liberamente. Userei la
[similarità delle rappresentazioni](https://proceedings.mlr.press/v97/kornblith19a.html)
per trovare candidati e poi sostituirei davvero quattro blocchi con quattro applicazioni
della stessa mappa. Misurerei su dati esclusi dalla scelta la perdita di qualità,
i parametri, i calcoli e la latenza, confrontando anche rimozione e sostituzione
casuale. Se la somiglianza resta alta ma la sostituzione fallisce, il risultato è
negativo. Nel confronto con modelli autoregressivi conteggerei anche il contesto e la
[cache di chiavi e valori](https://huggingface.co/docs/transformers/en/cache_explanation).
L'ultimo token da solo non descrive tutta la memoria disponibile.

**Modello di sé.** La prova più istruttiva del dialogo è quella in cui Adam0 inizialmente
si sbaglia. Una replica allineata lo convince finché non altera il ritmo. Nei 64 casi
costruiti, la discriminazione passa da 32 a 64 risposte corrette. Il PID viene dal sistema,
il concetto di software è scritto nelle frasi e la strategia di verifica è stata
progettata. Un dispositivo che copiasse anche le variazioni sarebbe indistinguibile
con questa prova. Il nucleo effettua anche una prova dopo un periodo di quiete e
distingue il ricordo dell'ultimo esito dalla lettura del filo attuale. Le condizioni di
iniziativa e astensione sono scritte nei pesi. Varierei ritardi e rumore, mantenendo
nascosta la sorgente, per misurare quanto costa ogni falsa attribuzione. Proverei poi a
fargli scegliere il momento dell'intervento in base agli errori di previsione accumulati.
Per la questione della coscienza terrei separati gli indicatori funzionali e
l'esperienza soggettiva. Un punto di partenza è il lavoro di
[Butlin e colleghi](https://arxiv.org/abs/2308.08708).

**Se dovessi scegliere un solo esperimento successivo**, generalizzerei la prova fra
due fasi. Varierei la lunghezza dell'anello, la distanza tra impulsi e la posizione
del collegamento. Prima di fissare i pesi calcolerei il primo tick in cui entrambi
gli impulsi possono raggiungere la sonda. Un'accuratezza superiore al 50% prima di
quel tick, sull'intera tabella di verità bilanciata, indicherebbe una dipendenza che
il modello ha tralasciato. Dopo quel tick il successo è possibile e va dimostrato.
Qui vedo il valore di Adam0. Dalla topologia si ricava una previsione sui limiti
di una capacità e poi si prova a smentirla con un intervento minimo.

L'[esperimento 11](esperimento-11.md) realizza questa proposta. La previsione
topologica non è mai stata smentita, e ne è emersa una legge: con un arco aggiuntivo
i due impulsi si incontrano in A solo se la loro distanza è multipla del periodo del grafo.
