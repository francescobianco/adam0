# AGENTS.md

Istruzioni per i coding agent che lavorano su questo repository.

Adam0 è una ricerca sulle reti neurali chiuse ad anello a pesi fissi: l'uscita torna
all'ingresso a ogni giro e si studia come evolve lo stato. I risultati e lo scopo di ogni
esperimento sono in `README.md`.

## Vincoli della ricerca

- **Niente addestramento classico** (gradiente, backpropagation). I pesi si costruiscono per
  ragionamento, e chi li progetta sono i coding agent: è la missione del progetto.
  Gli esperimenti 01 e 02 usano `least_squares` solo per cercare pesi equivalenti.
- **L'input sovrascrive** i neuroni su cui viene scritto, non si somma mai allo stato.
- Ogni rete costruita si confronta con un riferimento scritto in chiaro, senza pesi
  (`reference_solver`, `reference`, `regole` in `nucleo/prova.py`).
- I termini (strato di taglio, memoria latente e visibile, ι, ω, σ, μ, troncabile, perpetua)
  sono definiti in `docs/teoria-configurazioni-anello.md`: usarli con quel significato.

## Comandi

Servono Python 3 con numpy e scipy, e un compilatore C. Non c'è un file di dipendenze.

```
make adam0-prova     # compila il nucleo e lo verifica tutto, pochi secondi
make experiments     # esperimenti 01 e 03-07, circa mezzo minuto
make serve           # banco web su http://127.0.0.1:8000 senza aprire il browser (PORT=9000 per cambiare)
make adam0           # il nucleo dal vivo: interattivo, non termina da solo
python3 experiments/exp04_maze.py --trials 200 --show    # un solo esperimento
```

`make experiments` salta l'esperimento 02, che si lancia a mano. Non c'è un linter né una
suite di test oltre a `make adam0-prova`: gli esperimenti stampano i loro esiti, e vanno letti.

Per far girare il nucleo in modo ripetibile e senza terminale, da `nucleo/`:

```
./adam0 --semplice --dt-simulato 0.05 --giri 500 --rinasci --stato /tmp/prova.stato --copione FILE
```

Il copione ha righe `<giro> <messaggio o /comando>`. Con `--traccia` stampa lo stato prima
(S) e dopo (T) ogni giro. Senza `--stato` si scrive sulla memoria vera del nucleo,
`nucleo/stato/adam0.stato`.

## Come si tengono insieme i pezzi

**Esperimenti e banco.** `webapp/server.py` importa i moduli di `experiments/` e fa girare
quelle stesse reti un giro alla volta; `webapp/static/app.js` disegna soltanto. Nessuna rete
va reimplementata in JavaScript. Cambiare `build_network`, `loop_step` o gli indici dei
neuroni (`iM`, `iP`, ...) in un esperimento tocca quindi anche il server. Anche gli
esperimenti si importano tra loro: 02 usa 01, 03 usa 01 e 02,
05 usa 04.

Un esperimento nuovo richiede: il file in `experiments/`, le funzioni `api_*` e le rotte in
`server.py`, la voce in `EXPERIMENTS` di `app.js`, la riga nel `Makefile` e la sezione nel
README.

**Il nucleo.** La logica sta nei pesi, non nel C:

- `nucleo/genera_pesi.py` scrive ogni neurone nascosto come una regola leggibile e produce
  `nucleo/pesi/adam0.pesi`. Per cambiare un comportamento si modifica questo file.
- `nucleo/pesi/adam0.pesi` è generato ma versionato: mai modificarlo a mano,
  rigenerarlo con `make -C nucleo pesi` e committarlo insieme al generatore.
- `nucleo/adam0.c` è il processo che fa girare l'anello. Conosce solo il contratto del
  perimetro: i nomi dei neuroni di ingresso e uscita e i ruoli. Non deve contenere regole
  di comportamento.
- `nucleo/prova.py` riscrive le regole del nucleo in `regole()` e le confronta con il
  processo giro per giro. Una regola cambiata nel generatore va cambiata anche lì.

Due insidie:

- I neuroni con un nome senza `_` sono "del nucleo" e compaiono in `/stato` e nella traccia;
  quelli con `_` sono registri. Il nome di un neurone nuovo decide dove finisce.
- Lo stato salvato si controlla solo sul numero di neuroni. Se si riordina `STATO` senza
  cambiarne la lunghezza, la vecchia memoria viene letta nei neuroni sbagliati: serve
  `--rinasci`.

## Convenzioni

- Tutto in italiano: codice nuovo, commenti, output, documenti e commit. I nomi già in
  inglese negli esperimenti restano così.
- Il nucleo in C usa solo la libreria standard e le API di Linux. Il banco web non ha
  dipendenze né build oltre a numpy e scipy.
- Nei documenti si distingue ciò che è dimostrato, argomentato o congettura, e si dichiarano
  i limiti. I numeri riportati vengono da un'esecuzione reale.
- Le dimensioni delle reti e gli esiti sono citati in `README.md` e `ADAM0.md`: aggiornarli
  nello stesso commit quando cambiano.
- Commit: titolo in italiano alla terza persona ("Aggiunge...", "Rifà..."), poi un elenco
  puntato dei cambiamenti per file.
