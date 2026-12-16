# adam0

Ricerca sulla topologia delle reti neurali chiuse ad anello: l'uscita viene riportata
all'ingresso a ogni iterazione e si studia l'evoluzione temporale degli output a pesi fissi
(nessun addestramento).

Assunto della missione: le reti chiuse non si addestrano con i metodi classici del machine
learning, ma con coding agent e LLM. Gli agenti progettano e modificano i pesi in modo
mirato e conducono esperimenti di scoperta automatica. Riferimenti e ragionamento in
[ACKNOWLEDGMENTS.md](ACKNOWLEDGMENTS.md).

## Esperimento 01 — rete 2-3-2, chiusura diretta vs incrociata

`python3 experiments/exp01_loop_232.py`

- **A, esatto:** `W2' = S·W2`, `b2' = S·b2` (si scambiano le righe dello strato d'uscita).
  La rete incrociata ha gli stessi ingressi e gli stessi neuroni nascosti a ogni iterazione,
  con O1 e O2 scambiati.
- **B, esatto:** `W1' = W1·S` (si scambiano le colonne dello strato d'ingresso). Uscite
  identiche neurone per neurone, ma l'input iniziale va dato scambiato.
- **C, stretto (stesso input, stessi O1 e O2):** non esiste una formula chiusa. Basta però che
  `g(x0) = y0` e `g(S·y_{t-1}) = y_t`: si cercano i pesi W' numericamente.

## Esperimento 02 — versione stretta solo su reti caotiche

`python3 experiments/exp02_strict_chaotic.py`

Si tengono solo le reti la cui chiusura diretta è caotica (esponente di Lyapunov > 0.02,
circa l'1% delle reti con pesi ~ N(0,3)). Esito: la versione stretta **non** è esatta.
Con 20 o più punti dell'orbita l'errore a un passo si ferma intorno a 1e-4 (mediana) e la
traiettoria incrociata resta vicina alla diretta solo per circa 10 iterazioni.

L'unico ostacolo è il primo passo. I pesi B (`W1·S`) riproducono esattamente tutte le
transizioni dell'orbita (errore 1e-16) e sbagliano solo `g(x0)`. Con 17 parametri la rete
non riesce a correggere quel singolo punto senza rovinare gli altri, e il caos amplifica
lo scarto residuo.

## Esperimento 03 — dove si taglia l'anello è arbitrario

`python3 experiments/exp03_cut_point.py`

Nella 2-3-2 chiusa lo strato d'ingresso è solo una copia dell'uscita. L'anello vero ha due
gruppi di neuroni, O (2) e H (3), e la rete che vediamo dipende da dove lo tagliamo:

- **tagliato su O** è la 2-3-2 degli esperimenti precedenti;
- **tagliato su H** è una 3-2-3 con **gli stessi pesi**: primo strato `W2, b2`, secondo
  strato `W1, b1`.

Con lo stato iniziale corrispondente, `h0 = tanh(W1·x0 + b1)`, la 3-2-3 produce esattamente
la serie dei nascosti della 2-3-2. Il suo strato nascosto ripercorre la serie degli output.
Su 2000 reti casuali (10 caotiche) e 300 passi l'errore è **esattamente 0**: i calcoli sono
gli stessi, letti in un altro punto.

Cosa è arbitrario in una rete chiusa, e a quali condizioni:

| Scelta | Pesi equivalenti |
|---|---|
| come si chiude l'anello (diretta o incrociata) | esatti, a meno di permutazione (esp. 01) |
| quale neurone di uno strato chiamo O1 e quale O2 | esatti, a meno di permutazione |
| quale strato chiamo input e quale output | esatti, **gli stessi pesi** (esp. 03) |

Limite: un neurone singolo non è un taglio, perché il segnale passa anche dagli altri
neuroni dello stesso strato. Leggere un solo neurone è un'osservazione dell'anello. Per
Takens, in generale, basta a ricostruire la dinamica a regime. Scrivere in un solo neurone,
invece, restringe gli stati di partenza raggiungibili.
