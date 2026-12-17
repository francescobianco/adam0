# Riconoscimenti

Adam0 studia le reti neurali chiuse ad anello: l'uscita torna all'ingresso, i pesi restano
fissi e si osserva come evolvono gli output. Il progetto si appoggia su molti lavori
precedenti. Qui sono raccolti quelli più vicini, ognuno con una nota su cosa serve ad Adam0.

**Assunto della missione.** Adam0 non cerca un modo per addestrare le reti chiuse con i
metodi classici del machine learning (discesa del gradiente, backpropagation through time).
Le reti chiuse vengono addestrate da **coding agent e LLM**. Gli agenti ragionano sui pesi,
li costruiscono e li modificano in modo mirato, e conducono esperimenti di scoperta
automatica per capire cosa funziona.

> I riferimenti sono dati per autori, anno, titolo e sede. Prima di citarli in una
> pubblicazione vanno controllati sulle fonti originali.

---

## 1. Reti con l'uscita riportata all'ingresso

**J. J. Hopfield (1982)**, *Neural networks and physical systems with emergent collective
computational abilities*, PNAS.
Una rete in cui ogni neurone rientra negli altri evolve fino a stati stabili, cioè memorie.
È il primo esempio classico di una rete chiusa studiata per la sua evoluzione e non per una
singola risposta. È l'antenato diretto della lettura "input iniziale + evoluzione" di Adam0.

**M. I. Jordan (1986)**, *Serial order: a parallel distributed processing approach*,
ICS Report 8604, UC San Diego.
La rete di Jordan riporta **l'uscita** all'ingresso attraverso unità di contesto. È la
topologia più vicina alla chiusura O→I dei nostri esperimenti.

**J. L. Elman (1990)**, *Finding structure in time*, Cognitive Science.
Qui a tornare indietro è lo strato nascosto, non l'uscita. Serve a confrontare dove si
chiude l'anello: sull'uscita (Jordan, Adam0) o sullo stato interno (Elman).

**H. T. Siegelmann, E. D. Sontag (1995)**, *On the computational power of neural nets*,
Journal of Computer and System Sciences.
Una rete ricorrente finita, con pesi razionali, può simulare una macchina di Turing.
Fissa il tetto teorico di quello che una rete chiusa può calcolare.

**K. Funahashi, Y. Nakamura (1993)**, *Approximation of dynamical systems by continuous
time recurrent neural networks*, Neural Networks.
Le reti ricorrenti approssimano qualsiasi sistema dinamico su intervalli di tempo finiti.
È la base per affermare che una rete chiusa può *imitare* un'evoluzione temporale data.

## 2. Simmetrie dei pesi (il cuore dell'esperimento 01)

**H. J. Sussmann (1992)**, *Uniqueness of the weights for minimal feedforward nets with a
given input-output map*, Neural Networks.
**A. M. Chen, H. Lu, R. Hecht-Nielsen (1993)**, *On the geometry of feedforward neural
network error surfaces*, Neural Computation.
Per tanh, pesi diversi danno la stessa funzione solo in due modi: si permutano i neuroni
nascosti o se ne invertono i segni. Le nostre costruzioni A e B sono parenti di queste
simmetrie: là si permutano i neuroni nascosti, qui gli ingressi o le uscite. Questi lavori
indicano anche come dimostrare che *non esistono* altre soluzioni esatte, ed è proprio il
limite trovato nell'esperimento 02.

## 3. Dinamica e caos

**S. H. Strogatz (1994)**, *Nonlinear Dynamics and Chaos*, Addison-Wesley.
Riferimento per i concetti usati: punto fisso, ciclo, attrattore, coniugio tra mappe.
"Le due chiusure sono la stessa dinamica a meno di permutazione" è un coniugio.

**G. Benettin, L. Galgani, A. Giorgilli, J.-M. Strelcyn (1980)**, *Lyapunov characteristic
exponents for smooth dynamical systems…*, Meccanica.
Metodo del prodotto degli jacobiani con rinormalizzazione, usato nell'esperimento 02 per
stimare il massimo esponente di Lyapunov lungo un'orbita.

**H. Sompolinsky, A. Crisanti, H. J. Sommers (1988)**, *Chaos in random neural networks*,
Physical Review Letters.
Le reti ricorrenti casuali diventano caotiche quando i pesi superano una soglia. Spiega
perché le reti caotiche diventano più frequenti quando i pesi crescono, come visto
passando da N(0,2) a N(0,3).

**F. Takens (1981)**, *Detecting strange attractors in turbulence*, Lecture Notes in
Mathematics.
Sotto opportune ipotesi, i ritardi di un'osservazione scalare generica permettono di
ricostruire lo stato. Per una sonda specifica dell'anello occorre verificarle.

## 4. Reti profonde come anelli srotolati

Questo è il filone più vicino alla missione del progetto.

**P. J. Werbos (1990)**, *Backpropagation through time: what it does and how to do it*,
Proceedings of the IEEE.
Una rete ricorrente srotolata nel tempo è una rete profonda con pesi condivisi tra gli
strati. È la direzione opposta alla tesi di Adam0, ed è già un ponte formale tra le due.

**Q. Liao, T. Poggio (2016)**, *Bridging the gaps between residual learning, recurrent
neural networks and visual cortex*, arXiv:1604.03640.
Una ResNet con pesi condivisi tra i blocchi equivale a una rete ricorrente poco profonda,
con prestazioni vicine. È l'evidenza sperimentale più diretta a favore della tesi.

**W. E (2017)**, *A proposal on machine learning via dynamical systems*, Communications in
Mathematics and Statistics.
**R. T. Q. Chen, Y. Rubanova, J. Bettencourt, D. Duvenaud (2018)**, *Neural ordinary
differential equations*, NeurIPS.
La profondità è trattata come tempo: ogni strato è un passo di un sistema dinamico. Danno
il linguaggio matematico per dire "una rete profonda è un'evoluzione".

**S. Bai, J. Z. Kolter, V. Koltun (2019)**, *Deep equilibrium models*, NeurIPS.
Una rete con pesi condivisi e profondità infinita equivale a cercare il punto fisso di un
anello. Mostra che la lettura "a convergenza" di una rete chiusa si può addestrare e
regge il confronto sui compiti reali.

**M. Dehghani et al. (2019)**, *Universal Transformers*, ICLR.
**A. Graves (2016)**, *Adaptive computation time for recurrent neural networks*,
arXiv:1603.08983.
**A. Giannou et al. (2023)**, *Looped transformers as programmable computers*, ICML.
Sono transformer, o reti ricorrenti, che ripetono lo stesso blocco un numero variabile di
volte. Dimostrano che anche le architetture moderne guadagnano a funzionare come anelli.

## 5. Gli LLM sono già anelli

**A. Vaswani et al. (2017)**, *Attention is all you need*, NeurIPS.
Durante la generazione un LLM rimette in ingresso il token appena prodotto: è un anello
chiuso sull'uscita, con il contesto come memoria che cresce. È il punto di partenza del
ragionamento nella sezione finale.

**H. Ramsauer et al. (2021)**, *Hopfield networks is all you need*, ICLR.
Un passo di attenzione equivale a un passo di aggiornamento di una rete di Hopfield
moderna. Dentro un transformer ci sono quindi già, in forma nascosta, singoli passi di
una rete chiusa.

## 6. Sottoreti e motivi dentro le reti grandi

**R. Milo et al. (2002)**, *Network motifs: simple building blocks of complex networks*,
Science.
Le reti complesse, biologiche e non, sono fatte di piccoli schemi ricorrenti molto più
frequenti che nel caso casuale. È il modello metodologico per cercare "reti chiuse locali"
dentro una rete grande.

**J. Frankle, M. Carbin (2019)**, *The lottery ticket hypothesis*, ICLR.
Dentro una rete grande esistono sottoreti piccole che da sole fanno quasi tutto il lavoro.
Una rete grande va quindi letta come contenitore di reti piccole.

**C. Olah et al. (2020)**, *Zoom in: an introduction to circuits*, Distill.
**N. Elhage et al. (2021)**, *A mathematical framework for transformer circuits*,
Anthropic.
Studiano le reti addestrate come insiemi di circuiti locali interpretabili. Danno strumenti
pronti per isolare un sottocircuito e trattarlo come oggetto a sé.

## 7. Il cervello è fatto di anelli

**R. Lorente de Nó (1938)**, *Analysis of the activity of the chains of internuncial
neurons*, Journal of Neurophysiology.
**D. O. Hebb (1949)**, *The Organization of Behavior*, Wiley.
Sono i circuiti riverberanti e le assemblee cellulari: anelli locali di neuroni che
mantengono e trasformano l'attività nel tempo.

**R. J. Douglas, K. A. C. Martin (2004)**, *Neuronal circuits of the neocortex*, Annual
Review of Neuroscience.
La corteccia ripete un microcircuito canonico dominato dalle connessioni ricorrenti locali.
È l'analogo biologico dei "pattern anatomici autoinclusi".

**K. Kar, J. Kubilius, K. Schmidt, E. B. Issa, J. J. DiCarlo (2019)**, *Evidence that
recurrent circuits are critical to the ventral stream's execution of core object
recognition behavior*, Nature Neuroscience.
Le immagini difficili da riconoscere richiedono tempo in più, cioè ricorrenza. Un modello
puramente feedforward non spiega questi casi.

## 8. Addestrabilità delle reti chiuse (i limiti da conoscere)

**Y. Bengio, P. Simard, P. Frasconi (1994)**, *Learning long-term dependencies with
gradient descent is difficult*, IEEE Transactions on Neural Networks.
**S. Hochreiter, J. Schmidhuber (1997)**, *Long short-term memory*, Neural Computation.
Addestrare un anello lungo è difficile perché i gradienti svaniscono o esplodono. È il
motivo principale per cui il campo è passato ai feedforward, e ogni proposta di Adam0
deve farci i conti.

**H. Jaeger (2001)**, *The "echo state" approach to analysing and training recurrent
neural networks*, GMD Report 148.
**W. Maass, T. Natschläger, H. Markram (2002)**, *Real-time computing without stable
states*, Neural Computation.
Il reservoir computing tiene fisso l'anello e addestra solo la lettura. È vicino allo
spirito di Adam0: studiare l'evoluzione di una rete chiusa senza addestrarla.

## 9. Pesi progettati senza gradiente: agenti, LLM, scoperta automatica

Questo è il filone del *metodo* di Adam0.

**B. Romera-Paredes et al. (2024)**, *Mathematical discoveries from program search with
large language models*, Nature (FunSearch).
Un LLM propone programmi, un valutatore automatico li misura, i migliori tornano nel
prompt. Così ha trovato risultati matematici nuovi. Il punto chiave per Adam0 è che si
cerca nello spazio dei *programmi che costruiscono la soluzione*, non nello spazio delle
soluzioni. Per noi questo significa programmi che generano i pesi.

**A. Novikov et al. (2025)**, *AlphaEvolve: a coding agent for scientific and algorithmic
discovery*, Google DeepMind.
È l'evoluzione di FunSearch con un coding agent che modifica interi file di codice. È il
modello più vicino al ciclo che Adam0 vuole far girare sulle reti chiuse.

**J. Lehman et al. (2022)**, *Evolution through large models*, arXiv:2206.08896.
L'LLM fa da operatore di mutazione intelligente dentro un algoritmo evolutivo. Unisce il
punto 2 qui sotto (neuroevoluzione) alla capacità di un LLM di fare modifiche sensate e
non casuali.

**C. Yang et al. (2024)**, *Large language models as optimizers*, ICLR (OPRO).
L'LLM vede la storia delle soluzioni provate con il loro punteggio e ne propone di
migliori. È la forma più semplice di "addestramento pilotato" senza gradiente.

**C. Lu et al. (2024)**, *The AI Scientist: towards fully automated open-ended scientific
discovery*, arXiv:2408.06292.
Un agente formula ipotesi, scrive ed esegue esperimenti, analizza i risultati e scrive
l'articolo. È lo schema per la parte "esperimenti di scoperta automatica" di Adam0.

**G. Weiss, Y. Goldberg, E. Yahav (2021)**, *Thinking like transformers*, ICML (RASP).
**D. Lindner et al. (2023)**, *Tracr: compiled transformers as a laboratory for
interpretability*, NeurIPS.
Un algoritmo scritto come programma viene *compilato* direttamente nei pesi di un
transformer, senza addestramento. Dimostra che i pesi si possono scrivere a mano, con un
significato preciso. Le nostre costruzioni A e B dell'esperimento 01 sono un piccolo
esempio dello stesso principio.

**K. O. Stanley, R. Miikkulainen (2002)**, *Evolving neural networks through augmenting
topologies*, Evolutionary Computation (NEAT).
**T. Salimans et al. (2017)**, *Evolution strategies as a scalable alternative to
reinforcement learning*, arXiv:1703.03864.
Sono reti addestrate senza gradiente, evolvendo pesi e topologia. Danno la linea di base
da battere: un agente che ragiona deve fare meglio di una mutazione casuale a parità di
valutazioni.

**M. Schmidt, H. Lipson (2009)**, *Distilling free-form natural laws from experimental
data*, Science.
Leggi fisiche ricavate automaticamente dai dati con la ricerca simbolica. È il precedente
per "scoperta automatica" nel senso di trovare leggi, non solo soluzioni. Per Adam0 si
tratta di leggi che legano pesi e dinamica dell'anello.

## 10. Strumenti

**C. R. Harris et al. (2020)**, *Array programming with NumPy*, Nature.
**P. Virtanen et al. (2020)**, *SciPy 1.0*, Nature Methods.
**K. Levenberg (1944); D. W. Marquardt (1963)**: il metodo dei minimi quadrati non lineari
usato in `least_squares` per cercare i pesi della versione stretta.

---

# Ragionamento sulla missione

## Cosa abbiamo già in mano

- **Esperimento 01.** Per una rete 2-3-2 cambiare la chiusura (diretta o incrociata)
  equivale *esattamente* a permutare i pesi. Basta scambiare le uscite, oppure scambiare
  gli ingressi e dare il primo input scambiato. Il modo in cui si chiude l'anello non
  aggiunge capacità: sposta solo l'etichetta dei neuroni.
- **Esperimento 02.** Con lo stesso input e gli stessi O1 e O2 dal primo passo la
  ricerca numerica lascia un errore residuo. Un [controesempio](docs/critica-reti-chiuse.md)
  dimostra che l'equivalenza stretta è impossibile per almeno un'orbita.

Ne esce una tesi più precisa di quella di partenza. **La topologia della chiusura è una
simmetria dei pesi, valida una volta che il sistema è in evoluzione. Il transitorio
iniziale invece dipende dalla chiusura.**

## Perché una rete chiusa addestrata potrebbe battere un predittore feedforward

1. **Un LLM è già una rete chiusa, ma rozza.** In generazione l'uscita torna all'ingresso
   un token alla volta. L'anello però passa attraverso un collo di bottiglia discreto:
   un token scelto da una distribuzione, che butta via quasi tutto lo stato interno.
   Una rete chiusa che rimette in ingresso il proprio stato continuo conserverebbe
   quell'informazione da un passo all'altro.
2. **Profondità adattiva.** Un feedforward spende lo stesso calcolo su ogni input. Un
   anello può iterare finché lo stato non converge: più passi per i problemi difficili,
   meno per quelli facili. Lo indicano ACT, Universal Transformers, DEQ e, nel cervello,
   Kar et al.
3. **Meno parametri a parità di profondità.** Se gli strati di una rete profonda sono
   quasi ripetizioni dello stesso blocco (Liao & Poggio), un anello ottiene la stessa
   funzione con un blocco solo.
4. **Il tempo è nella struttura, non nell'input.** Un predittore feedforward vede il tempo
   solo come una finestra di dati. Una rete chiusa *è* un sistema dinamico: punti fissi,
   cicli e attrattori sono i suoi stati naturali, e possono rappresentare memorie,
   ritmi e piani.

**Contro, da prendere sul serio:**
- Addestrare un anello lungo col gradiente è difficile (Bengio et al. 1994). Per Adam0 è
  proprio la ragione del metodo scelto (vedi sotto): non usiamo il gradiente. Resta il
  fatto che l'anello sia sensibile ai pesi, qualunque sia il metodo.
- Il feedforward si addestra in parallelo su tutta la sequenza. Un anello è sequenziale,
  e su hardware moderno è più lento.
- Il caos è un rischio concreto. L'esperimento 02 mostra che uno scarto di 1e-4 dopo
  circa 10 iterazioni non è più controllabile. Una rete chiusa utile deve restare in un
  regime stabile, oppure deve essere letta in modo robusto al caos (statistiche
  dell'attrattore, non traiettorie punto per punto).

La tesi va quindi formulata come ipotesi da verificare, non come risultato: *per compiti
che richiedono stato e iterazione, una rete chiusa addestrata raggiunge le prestazioni di
un feedforward con meno parametri e con calcolo adattivo.*

## Come intendiamo addestrare: agenti, non gradiente

Il gradiente tratta i pesi come numeri da spingere un po' alla volta. Un agente invece li
può trattare come un progetto. Può:

- **Costruire per ragionamento.** Le costruzioni A e B sono nate così: un ragionamento su
  permutazioni ha dato pesi esatti per ogni rete, dove una ricerca numerica arriva solo
  vicino (esperimento 02, errore circa 1e-4).
- **Scrivere programmi che generano pesi**, come FunSearch e AlphaEvolve, invece di
  emettere valori numerici. Un programma può descrivere una rete di qualsiasi dimensione,
  e si può leggere, verificare e generalizzare.
- **Comporre.** Una rete grande si costruisce da reti chiuse piccole già capite, come si
  compila un algoritmo in Tracr. Questo si collega direttamente all'idea di reti chiuse
  locali qui sotto.
- **Condurre esperimenti.** L'agente formula un'ipotesi ("questa chiusura è equivalente a
  quella"), scrive l'esperimento, lo esegue, legge i numeri e corregge l'ipotesi. È il
  ciclo che abbiamo già fatto a mano con gli esperimenti 01 e 02.

Il ciclo di base di Adam0 diventa quindi:

```
ipotesi → l'agente scrive il programma che genera i pesi → esecuzione dell'anello
        → valutatore automatico (dinamica attesa vs osservata) → ipotesi corretta
```

**Rischi di questo metodo, da misurare:**
- **Scala.** I successi attuali (FunSearch, AlphaEvolve, Tracr) riguardano oggetti piccoli
  o molto strutturati. Non è dimostrato che funzioni per reti con milioni di pesi. La
  composizione di reti piccole è la scommessa che dovrebbe rendere il problema gestibile.
- **Il valutatore decide tutto.** L'agente ottimizza quello che si misura. Un valutatore
  debole porta a soluzioni che lo aggirano. Il caos rende questo rischio più alto, perché
  i confronti tra traiettorie punto per punto non sono affidabili.
- **Confronto onesto.** Ogni risultato va confrontato con la neuroevoluzione (NEAT, ES) e,
  dove si può, con il gradiente, a parità di valutazioni. Così si capisce quanto aggiunge
  davvero l'agente.

## Le reti chiuse come pattern anatomici dentro le reti grandi

Un feedforward, come grafo, non contiene cicli: nessun neurone influenza sé stesso. Una
rete chiusa può comunque esserci dentro "srotolata". Basta che una catena di strati
applichi più volte, quasi la stessa trasformazione, a un sottoinsieme di neuroni. Lo stream
residuo dei transformer rende la cosa naturale. Ogni blocco aggiunge un piccolo
aggiornamento allo stesso vettore di stato, cioè fa un passo di un sistema dinamico
(E 2017, Chen et al. 2018). Se in più blocchi consecutivi una certa sottorete fa la stessa
cosa, quel tratto di profondità è un anello locale.

Si arriva così all'idea di **local closed network**:

> una sottorete piccola (pochi neuroni o direzioni dello stream residuo) la cui azione,
> ripetuta su più strati consecutivi, è ben approssimata dall'iterazione di un'unica mappa
> chiusa su sé stessa.

Se queste sottoreti esistono e sono frequenti, come i *network motifs* di Milo et al. o
il microcircuito canonico della corteccia, allora **studiare una rete grande diventa
studiare un catalogo di reti chiuse locali e come si collegano tra loro**. È un'analisi
dinamica dei circuiti, in linea con il lavoro sui circuiti di Olah ed Elhage, e gli
esperimenti di Adam0 sulle reti minime ne sono il vocabolario di base.

L'esperimento 01 aggiunge un dettaglio utile. Due anelli che differiscono solo per come si
chiudono sono la stessa dinamica a meno di permutazione. Nel catalogo vanno quindi
contati una volta sola, e la classificazione si fa *a meno di simmetrie*.

## Prossimi esperimenti suggeriti

1. **Dimostrazione formale** dell'esperimento 01 per una rete n-m-n qualsiasi e una
   permutazione qualsiasi della chiusura. Più l'unicità, sulla scia di Sussmann 1992:
   nessun'altra soluzione esatta.
2. **Lettura in regime.** Ripetere l'esperimento 02 scartando il transitorio iniziale e
   confrontando gli attrattori (statistiche, esponenti di Lyapunov) invece delle
   traiettorie.
3. **Srotolamento.** Addestrare una piccola ResNet con pesi liberi e misurare quanto i suoi
   blocchi sono vicini a ripetizioni di uno stesso blocco (Liao & Poggio, misurato).
4. **Caccia agli anelli locali.** In un modello piccolo pubblico, cercare sottospazi dello
   stream residuo dove strati consecutivi applicano mappe quasi uguali. Poi contarli come
   motivi.
5. **Confronto diretto.** Stesso compito sequenziale, stesso numero di parametri: rete
   chiusa con lettura a convergenza contro feedforward.
6. **Primo ciclo di addestramento guidato da agente.** Data una dinamica obiettivo per la
   2-3-2 chiusa (un punto fisso dato, poi un ciclo di 2, poi un ciclo di 3), un agente
   scrive programmi che generano i pesi, con un valutatore automatico. Si confronta con
   una strategia evolutiva a parità di valutazioni.
