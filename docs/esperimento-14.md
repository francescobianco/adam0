# Esperimento 14 · Piccole reti innestate e macchie di confine

[`nucleo/moduli.py`](../nucleo/moduli.py) · [`experiments/exp14_innesti.py`](../experiments/exp14_innesti.py) ·
`make innesti`

**Risultato principale.** Tre piccole reti specializzate si innestano nel nucleo congelato
senza cambiarne il comportamento. Seguono esattamente le loro regole in chiaro. Macchie
casuali nella zona dell'innesto creano accoppiamento, ma quasi sempre rompono la voce
dell'ospite o la funzione dell'innesto. La coesione utile compare al massimo in una
prova su tre, e solo con magnitudini fra 10⁻⁶ e 10⁻³ su pochi collegamenti di confine.

## Come si innesta

Un modulo aggiunge neuroni in coda allo stato e ai nascosti di una **copia** del file
dei pesi. Legge per nome alcuni neuroni dell'ospite e scrive solo i propri. Il processo C
riceve il file e non sa nulla dei moduli. I neuroni del modulo hanno nomi senza «_»,
quindi compaiono nella traccia.

| Modulo | Legge | Stato | Regola in chiaro |
|---|---|---|---|
| orologio | DT | GFASE, GONDA | x = φ + DT; φ' = x − [x > 1]; onda' = [x > ½] − [x > 1] |
| massimo | CPU | GMAX | M' = M + relu(CPU − M) |
| contatore | F | GC0…GC3 | il registro a una cella accesa avanza quando F = 1 |

Il contatore legge `F`, che vale 1 solo nel giro dell'evento. `EVENTO` conserva l'intensità
dell'evento per centinaia di giri, quindi non è un impulso.

Con i tre moduli la rete passa da 869-2091-869 a 876-2104-876. Sul copione di 900 giri
la voce e i 29 neuroni del nucleo dell'ospite restano identici. Lo scarto fra i neuroni
dell'innesto e le regole in chiaro è esattamente 0. Il contatore finisce in GC3 dopo i tre
eventi e il massimo vale 0,95, il carico più alto del copione.

## Zone e misure

Le celle che toccano l'innesto si dividono in tre zone:

- **interno:** da un neurone dell'innesto a un neurone dell'innesto (182 celle);
- **verso l'innesto:** dall'ospite all'innesto (25.934 celle);
- **verso l'ospite:** dall'innesto all'ospite (25.934 celle).

La zona **confine** unisce le ultime due. Le macchie cadono solo dentro la zona scelta
e si ritagliano sui suoi bordi.

Misure fissate prima della prima esecuzione, con tre esecuzioni per configurazione:

- **ascolto:** l'innesto cambia se all'ospite si dice un dialogo diverso, con le stesse
  scritture del mondo. Senza macchie vale 0, perché DT, CPU e F sono uguali.
- **influenza:** l'ospite cambia se l'innesto nasce in uno stato diverso. Senza macchie vale 0.
- **integrità:** la voce dell'ospite rispetto a quella pulita.
- **funzione:** quota di giri in cui l'innesto dista al massimo 0,05 dalle sue regole in chiaro.
- **coesione utile:** ascolto > 0, influenza > 0, integrità ≥ 0,9 e funzione ≥ 0,9.

## Risultati

Griglia principale: 4 zone, magnitudo 0,01–3, copertura della zona 0,1%–10%, raggio 0 e 2,
tre semi, 360 configurazioni. Medie su raggi e semi, alla magnitudo 0,01:

| Zona | Copertura | Ascolto | Influenza | Integrità | Funzione | Coesione utile |
|---|---:|---:|---:|---:|---:|---:|
| interno | 0,1% | 0% | 0% | 100% | 86,1% | 0% |
| interno | 10% | 0% | 0% | 100% | 6,6% | 0% |
| verso l'innesto | 0,1% | 7,3% | 0% | 100% | 83,6% | 0% |
| verso l'innesto | 10% | 80,2% | 0% | 100% | 7,8% | 0% |
| verso l'ospite | 0,1% | 0% | 4,3% | 52,4% | 100% | 0% |
| verso l'ospite | 10% | 0% | 46,6% | 0% | 100% | 0% |
| confine | 0,1% | 12,8% | 3,8% | 38,8% | 71,2% | 16,7% |
| confine | 1% | 44,2% | 9,7% | 10,6% | 15,6% | 0% |

A magnitudini maggiori la coesione utile è sempre 0.

- **Ogni direzione fa una cosa sola.** Le celle verso l'innesto lo fanno ascoltare,
  quelle verso l'ospite gli danno influenza. Il danno ricade su chi riceve.
- **L'ospite è il più fragile.** Bastano pochi collegamenti a magnitudo 0,01 per
  dimezzare la sua voce. È il meccanismo del battito dell'esperimento 13: l'orologio e
  l'onda dell'innesto sono quasi sempre accesi e portano il loro ritmo nell'ospite.
- **Le macchie interne non creano coesione.** Danneggiano solo la funzione.

**Esplorazione aggiunta dopo la griglia** (zona confine, magnitudo 10⁻⁶–10⁻², 60 prove,
[CSV](risultati/exp14-confine-piccole.csv)):

| Magnitudo | Copertura | Ascolto | Influenza | Integrità | Funzione | Coesione utile |
|---:|---:|---:|---:|---:|---:|---:|
| 10⁻⁶ | 1% | 19,3% | 0,6% | 88,3% | 95,2% | 16,7% |
| 10⁻⁴ | 1% | 32,7% | 2,4% | 76,5% | 95,2% | 16,7% |
| 10⁻³ | 0,1% | 14,0% | 2,4% | 60,4% | 100% | 33,3% |
| 10⁻³ | 1% | 37,4% | 7,9% | 19,5% | 57,0% | 0% |

Anche a 10⁻⁶ l'innesto ascolta e l'ospite talvolta cambia voce. Alcune soglie dell'ospite
hanno margine nullo, come già visto nell'esperimento 13, e i gradini dell'innesto
trasformano scarti minimi in un giro di anticipo o di ritardo.

## Che cosa se ne ricava

Una macchia casuale non sa dove stia il collegamento utile. Crea accoppiamento, ma
l'accoppiamento casuale è rumore per chi lo riceve. La coesione che sopravvive è rara e debole:
7 prove su 420, e in queste l'innesto cambia fra lo 0,03% e il 2,1% dello stato dell'ospite.

Per cucire davvero innesto e ospite servono collegamenti con una direzione e un senso.
Due strade possibili:

1. **Progettarli**, come i pesi del nucleo. Per esempio far leggere GMAX alla regola che
   risponde sulla macchina.
2. **Selezionare le macchie.** Generarne molte, tenere solo quelle che aumentano ascolto
   e influenza senza far scendere integrità e funzione, e comporle. È una ricerca senza
   gradiente, ma è comunque una forma di ottimizzazione sui risultati: va deciso se rientra
   nella missione del progetto.

## Limiti

- Tre moduli, un copione, tre semi per configurazione: le quote di coesione utile si
  basano su sei prove per cella della tabella.
- L'influenza si misura con un solo stato di nascita alternativo dell'innesto.
- Il criterio della funzione (0,05) è indulgente per l'orologio e severo per il contatore.
