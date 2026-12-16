# Adam0 · il nucleo cognitivo come processo
CC ?= cc
CFLAGS ?= -O2 -Wall -Wextra

.PHONY: vivi pesi prova pulisci

adam0: adam0.c
	$(CC) $(CFLAGS) -o $@ $< -lm

pesi: pesi/adam0.pesi

pesi/adam0.pesi: genera_pesi.py
	python3 genera_pesi.py

# Dà vita al nucleo: scrivi i comandi qui sotto, Ctrl-C per farlo dormire.
vivi: adam0 pesi
	mkdir -p stato
	./adam0 --porta stato/porta

prova: adam0 pesi
	python3 prova.py

pulisci:
	rm -f adam0
