PORT ?= 8000

.PHONY: start serve experiments adam0 adam0-prova

## Avvia il banco degli esperimenti e apre la pagina nel browser
start:
	python3 webapp/server.py --port $(PORT)

## Come start, senza aprire il browser
serve:
	python3 webapp/server.py --port $(PORT) --no-browser

## Esegue tutti gli esperimenti da riga di comando
experiments:
	cd experiments && python3 exp01_loop_232.py --strict-trials 5
	cd experiments && python3 exp03_cut_point.py
	cd experiments && python3 exp04_maze.py --trials 200
	cd experiments && python3 exp05_maze_key.py --trials 200
	cd experiments && python3 exp06_number_memory.py
	cd experiments && python3 exp07_sine_clock.py

## Dà vita al nucleo cognitivo: il processo C che fa girare l'anello per sempre
adam0:
	$(MAKE) -C nucleo vivi

## Verifica il nucleo: processo C contro regole in chiaro, comportamenti, sonno e risveglio
adam0-prova:
	$(MAKE) -C nucleo prova
