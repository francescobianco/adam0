# Adam0 · il nucleo cognitivo come processo
CC ?= cc
PYTHON ?= python3
CFLAGS ?= -O2 -Wall -Wextra

.PHONY: vivi pesi prova pulisci

adam0: adam0.c innesto.c innesto.h
	$(CC) $(CFLAGS) -o $@ adam0.c innesto.c -lm

pesi: pesi/adam0.pesi

pesi/adam0.pesi: genera_pesi.py
	$(PYTHON) genera_pesi.py

pesi/adam0-io.pesi: genera_pesi.py genera_io.py
	cd .. && $(PYTHON) -m nucleo.genera_io

# Dà vita al nucleo: scrivi i comandi qui sotto, Ctrl-C per farlo dormire.
vivi: adam0 pesi
	mkdir -p stato
	./adam0 --porta stato/porta

prova: adam0 pesi
	$(PYTHON) prova.py

pulisci:
	rm -f adam0
