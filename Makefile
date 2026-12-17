PORT ?= 8000
PYTHON ?= python3
# Un thread BLAS per strato. Il parallelismo fra strati è esplicito.
ESEGUI = OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 $(PYTHON)
ESPERIMENTO = $(ESEGUI) -m
INNESTI = nucleo/innesti
DONATORE = $(INNESTI)/qwen2.5-0.5b-12.safetensors
CIRCUITO = $(INNESTI)/qwen2.5-0.5b-12.bin

.PHONY: start serve experiments adam0 adam0-prova
.PHONY: sincrono benchmark donatore verifica-donatore innesto trapianto
.PHONY: pesi-io adam0-io adam0-io-qwen dialogo dialogo-qwen prova incontro
.PHONY: lettore parafrasi macchie dove cosa innesti

## Avvia il banco degli esperimenti e apre la pagina nel browser
start:
	$(ESPERIMENTO) webapp.server --port $(PORT)

## Come start, senza aprire il browser
serve:
	$(ESPERIMENTO) webapp.server --port $(PORT) --no-browser

## Esegue gli esperimenti offline (campione breve per il 02, donatore escluso)
experiments:
	$(ESEGUI) experiments/exp01_loop_232.py --strict-trials 5
	$(ESEGUI) experiments/exp02_strict_chaotic.py --nets 2 --T-fit 5 20 --restarts 2
	$(ESEGUI) experiments/exp03_cut_point.py
	$(ESEGUI) experiments/exp04_maze.py --trials 200
	$(ESEGUI) experiments/exp05_maze_key.py --trials 200
	$(ESEGUI) experiments/exp06_number_memory.py
	$(ESEGUI) experiments/exp07_sine_clock.py
	$(MAKE) sincrono dialogo incontro

## Dà vita al nucleo cognitivo: il processo C che fa girare l'anello per sempre
adam0:
	$(MAKE) -C nucleo vivi

## Verifica il nucleo: processo C contro regole in chiaro, comportamenti, sonno e risveglio
adam0-prova:
	$(MAKE) -C nucleo prova

## Esperimento 08, con o senza la misura delle prestazioni
sincrono:
	$(ESPERIMENTO) experiments.exp08_sync

benchmark:
	$(ESPERIMENTO) experiments.exp08_sync --benchmark

## Il download è esplicito. Le prove offline funzionano anche senza il donatore.
donatore:
	$(ESPERIMENTO) nucleo.donatore

verifica-donatore:
	$(ESPERIMENTO) experiments.verifica_qwen

$(DONATORE):
	@echo "Manca il circuito locale. Esegui make donatore per scaricare il blocco 12 di Qwen." >&2
	@exit 1

$(CIRCUITO): $(DONATORE) nucleo/donatore.py nucleo/innesto.py nucleo/esporta.py
	$(ESPERIMENTO) nucleo.esporta

innesto: $(CIRCUITO)

## Esperimento 09, completo di controlli e tracce per ogni seme
trapianto: $(DONATORE)
	$(ESPERIMENTO) experiments.exp09_graft --csv risultati/standard.csv --tracce risultati/standard
	$(ESPERIMENTO) experiments.exp09_graft --difficile --csv risultati/difficile.csv --tracce risultati/difficile

## Esperimento 10. Ciascun profilo ha una memoria e una porta proprie.
pesi-io:
	$(MAKE) -C nucleo adam0 pesi/adam0-io.pesi

adam0-io: pesi-io
	mkdir -p nucleo/stato
	nucleo/adam0 --sincrono --pesi nucleo/pesi/adam0-io.pesi --stato nucleo/stato/io.stato --porta nucleo/stato/io.porta

adam0-io-qwen: pesi-io innesto
	mkdir -p nucleo/stato
	nucleo/adam0 --sincrono --pesi nucleo/pesi/adam0-io.pesi --innesto $(CIRCUITO) --stato nucleo/stato/io-qwen.stato --porta nucleo/stato/io-qwen.porta

dialogo:
	$(ESPERIMENTO) experiments.exp10_self --repliche

dialogo-qwen: innesto
	$(ESPERIMENTO) experiments.exp10_self --repliche --innesto $(CIRCUITO)

## Esperimento 11, previsione topologica e misura per L da 2 a 6
incontro:
	$(ESPERIMENTO) experiments.exp11_incontro

## Esperimento 12. Il download è esplicito: circa 127 MB (tokenizer e strati 0-3 di Qwen).
lettore:
	$(ESPERIMENTO) nucleo.lettore

parafrasi:
	$(ESPERIMENTO) experiments.exp12_parafrasi

## Esperimento 13. Le macchie si applicano a una copia del modello congelato.
macchie:
	$(ESPERIMENTO) experiments.exp13_macchie --csv docs/risultati/exp13-tutte.csv
	$(ESPERIMENTO) experiments.exp13_macchie --solo-esistenti --csv docs/risultati/exp13-esistenti.csv

## Esperimento 13, seconda fase: una macchia puntiforme alla volta
dove:
	$(ESPERIMENTO) experiments.exp13_dove

## Esperimento 13, terza fase: che cosa cambia nella voce (dopo make dove)
cosa:
	$(ESPERIMENTO) experiments.exp13_cosa

## Esperimento 14: piccole reti innestate e macchie nella zona dell'innesto
innesti:
	$(ESPERIMENTO) experiments.exp14_innesti

prova: adam0-prova pesi-io
	$(ESPERIMENTO) unittest discover -s tests -v
