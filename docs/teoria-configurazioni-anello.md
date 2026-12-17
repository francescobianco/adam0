# Teoria delle Configurazioni d'Anello (TCA)

Una classificazione applicativa delle reti chiuse. La TCA non descrive *cosa calcola* una
rete, ma *come la usiamo*:

- quali neuroni scriviamo quando arriva un input;
- quali leggiamo;
- quali lasciamo correre liberi, portando con sé il passato.

Si affianca alla prima classificazione operativa di Adam0, troncabile o perpetua, che
descrive invece come usiamo il *tempo*.

Le reti ad anello chiuso, insieme alla TCA e al tetraedro, formano il quadro che in Adam0
chiamiamo **teoria della mente**. Il nome è una libertà letteraria: non si parla di mente
umana e non c'è una posizione cognitivista presa in partenza.

> **Campo di validità.** Nel giro sequenziale qui descritto il taglio raccoglie tutto
> lo stato persistente. Nel [clock sincrono](esperimenti-08-10.md) ogni strato ha
> memoria propria e un intervento su un solo taglio può lasciare intatte altre fasi.
> La [nota critica](critica-reti-chiuse.md) distingue stato e letture, esamina P1–P10
> e propone prove riproducibili per delimitare queste affermazioni.

---

## 1. Punto di partenza

Tre fatti già stabiliti negli esperimenti:

1. **Il taglio è arbitrario** (esperimento 03). Una rete chiusa è un anello di strati, e
   la rete feedforward che vediamo dipende solo da dove lo tagliamo.
2. **Il nome dei neuroni è arbitrario** (esperimento 01). Permutare i neuroni e i pesi
   insieme non cambia la dinamica.
3. **L'input sovrascrive (postulato di Adam0).** Mandare un input significa sostituire il
   valore di alcuni neuroni dello strato di taglio. Adam0 si occupa solo di applicazioni di
   questo tipo: le reti in cui l'input si somma allo stato sono fuori dal suo campo.

## 2. Definizioni

Sia **C** lo strato di taglio scelto, con **n** neuroni. Una *configurazione* è una coppia
di sottoinsiemi di C:

- **I** = neuroni **scritti** quando arriva un input (sovrascritti);
- **O** = neuroni **letti** come output dell'applicazione.

C si divide in quattro regioni disgiunte:

| Regione | Definizione | Nome | Ruolo |
|---|---|---|---|
| **E** | scritti e letti (I ∩ O) | **eco** | canale su cui si scrive e da cui si legge |
| **S** | scritti, non letti (I \ O) | **ingresso puro** | dove entra il comando |
| **V** | letti, non scritti (O \ I) | **memoria visibile** | porta il passato e lo mostra |
| **L** | né scritti né letti | **memoria latente** | porta il passato senza mostrarlo |

Le quattro frazioni `e + s + v + l = 1` descrivono la configurazione. Gli indici derivati:

| Indice | Formula | Significato |
|---|---|---|
| ι, ingresso | e + s = \|I\|/n | quanta parte dello stato comanda l'input |
| ω, uscita | e + v = \|O\|/n | quanta parte dello stato leggiamo |
| **μ, memoria strutturale** | v + l = 1 − ι | quanta parte dello stato sopravvive a un nuovo input |
| σ, sovrapposizione | e = \|I ∩ O\|/n | quanta parte del canale è condivisa tra ingresso e uscita |

Il tuo esempio: 30% ingresso, 20% uscita, nessuna sovrapposizione. Si ha
`s = 0.30, v = 0.20, e = 0, l = 0.50`, quindi **μ = 70%**, di cui 20% visibile e 50%
latente.

### Il tetraedro delle configurazioni

Poiché `e + s + v + l = 1`, ogni configurazione è un punto di un **tetraedro** (un simplesso
a 3 dimensioni). Ai quattro vertici ci sono le configurazioni pure:

| Vertice | Configurazione | Applicazione tipica |
|---|---|---|
| E = 1 | si scrive e si legge tutto lo strato | trasformatore istantaneo: input → evoluzione → lettura, poi reset |
| S = 1 | si scrive tutto, si legge altrove | come sopra, con lettura su un altro strato |
| V = 1 | non si scrive mai, si legge tutto | generatore autonomo: la rete gira da sola |
| L = 1 | non si scrive né si legge | rete muta: senza interfaccia (caso limite) |

Ogni applicazione reale sta dentro il tetraedro.

### Risoluzione

Con n neuroni le frazioni sono multipli di 1/n: la 2-3-2 tagliata su O ammette solo
0%, 50% e 100%. Per avere configurazioni fini servono strati di taglio larghi. Lo stesso
anello tagliato altrove, per esempio 3-2-3 con n = 3, ha un'altra griglia di configurazioni.

## 3. Proposizioni

Lo stato di ciascuna è indicato tra parentesi: **dimostrata**, **argomentata**,
**congettura**.

**P1 – Reset (dimostrata).** Se ι = 1, cioè si sovrascrive un taglio completo, l'evoluzione
dopo l'input dipende solo dal nuovo input, per qualsiasi peso. La rete è *senza memoria*.

**P2 – Necessità della memoria (dimostrata).** Se l'evoluzione dopo un input dipende dagli
input precedenti, allora μ > 0. La memoria richiede che resti un cammino attorno all'anello
che non passa per neuroni sovrascritti.

**P3 – Strutturale non è effettiva (argomentata).** μ > 0 rende la memoria *possibile*, non
la garantisce. La **memoria effettiva** dipende dai pesi, e la rete può:
- ignorare i neuroni non scritti (pesi in uscita nulli) → memoria effettiva 0;
- ricalcolarli al primo giro dalla sola parte scritta → memoria effettiva 0;
- dimenticare gradualmente (dinamica contrattiva) → memoria che decade nel tempo;
- conservarli o trasformarli in modo distinguibile → memoria effettiva piena.

Quindi μ è un **tetto**, e la memoria effettiva va misurata.

**P4 – Senza memoria non richiede ι = 1 (argomentata).** Per P3, una rete con ι < 1 può
essere senza memoria effettiva. ι = 1 è il modo che funziona *per ogni peso*, non l'unico.

**P5 – Invarianza per permutazione (dimostrata, da esperimento 01).** Due configurazioni
con le stesse quattro frazioni e i pesi permutati di conseguenza sono equivalenti. La
classificazione per frazioni è ben definita a meno di come si chiamano i neuroni.

**P6 – Dipendenza dal taglio (argomentata).** Le frazioni dipendono dallo strato di taglio
scelto, ma P1 vale per *qualunque* strato: sovrascriverne uno intero azzera la memoria.

**P7 – Memoria e continuità perpetua (congettura).** Un'applicazione perpetua comandata
dall'input richiede μ > 0 se il cambio di input non deve interrompere il funzionamento.
Esempio: un generatore d'onda a cui si cambia la frequenza senza saltare di fase deve
conservare lo stato dell'oscillatore.

## 4. Unione con la classificazione temporale

| | **Troncabile** | **Perpetua** |
|---|---|---|
| **μ = 0** (senza memoria) | ogni input produce un racconto indipendente. *Es.: labirinto → percorso (esp. 04), foto → descrizione* | ogni input riavvia il funzionamento da capo. *Es.: generatore con reset a ogni comando* |
| **0 < μ < 1** (memoria parziale) | il racconto dipende anche dagli input precedenti. *Es.: dialogo, dove ogni risposta tiene conto della conversazione* | il funzionamento continua e l'input lo modula. *Es.: generatore d'onda pilotato senza salti di fase* |
| **μ = 1** (nessun input dopo l'avvio) | un unico racconto dall'input iniziale | generatore autonomo. *Es.: oscillatore, orologio* |

## 5. Gli esperimenti nella TCA

| Esperimento | Taglio C | ι | ω | σ | μ | Tempo |
|---|---|---|---|---|---|---|
| 01–03, rete 2-3-2 | O (n = 2) | 100% | 100% | 100% | 0% | lettura dell'evoluzione |
| 04, labirinto | stato (n = 138) | 100% all'avvio | 4/138 ≈ 3% (o 1/138) | ≈ 3% | 0% | troncabile |
| 04, cambio di labirinto senza riscrivere la direzione | stato | 128/138 ≈ 93% | ≈ 3% | ≈ 3% | ≈ 7% | troncabile con memoria (involontaria) |
| 05, labirinto con chiave, input 2 in C0 | stato (n = 203) | 100% | ≈ 2% | ≈ 2% | 0% | troncabile senza memoria: non esce |
| 05, input 2 in C1 | stato | 202/203 | ≈ 2% | ≈ 2% | 0.5% (solo CHIAVE, latente) | troncabile con memoria: esce |
| 05, input 2 in C2 | stato | 128/203 | ≈ 2% | 0 | 37% | troppa memoria: resta fermo |
| 07, sinusoide con tempo | stato (n = 3) | 1/3 (DT, continuo) | 1/3 (SIN) | 0 | 67% per evento, 67% per giro | perpetua: indipendente dal clock |
| 06, memoria dei numeri | stato (n = 124) | 11/124 ≈ 9% | 13/124 ≈ 10% | 0 | 91% (10% visibile: la luce; 81% latente: il registro) | troncabile con memoria: la luce sfuma, il registro resta |

## 6. Misure ed esperimenti proposti

- **Memoria effettiva.** Due storie di input diverse, poi lo stesso nuovo input: quanto
  differiscono le evoluzioni successive, e per quanto tempo. Si confronta con μ.
- **Memoria effettiva su reti casuali** (esperimento da fare). La memoria effettiva in funzione di μ, separando
  memoria visibile e latente. Verifica P3 e P4 e misura quanto spesso il tetto μ viene
  raggiunto.
- **Estensione temporale.** La *cadenza*, cioè ogni quanti giri arriva un nuovo input, è
  sviluppata nella sezione 7.

## 7. Input continui e input a richiesta

L'esperimento 07 introduce un secondo modo di scrivere. Finora l'input arrivava **a
richiesta**: una foto, una cifra, un evento, poi la rete girava da sola. Il generatore
indipendente dal clock riceve invece il tempo trascorso **a ogni giro**. È un input
**continuo**.

Il problema del mondo fisico, che misura il tempo mentre la rete conta i giri, si assorbe
così: un **timer a decadimento** (o un cronometro) viene letto in un ingresso a scrittura
continua. Lo studio dedicato è `docs/studio-invarianza-clock.md`.

### 7.1 Definizioni

L'insieme dei neuroni scritti si divide in due:

- **I_c**, scritti **continuamente**: riscritti a ogni giro (sensori, tempo, timer);
- **I_d**, scritti **a richiesta**: riscritti solo quando arriva un evento (comandi, foto,
  cifre).

| Indice | Formula | Significato |
|---|---|---|
| ι_c, ingresso continuo | \|I_c\|/n | quanta parte dello stato il mondo impone a ogni giro |
| ι_d, ingresso a richiesta | \|I_d\|/n | quanta parte dello stato un evento sostituisce |
| **μ_giro**, memoria tra un giro e l'altro | 1 − ι_c | quanto stato la rete porta da un giro al successivo |
| **μ_evento**, memoria attraverso un evento | 1 − ι_c − ι_d | quanto stato sopravvive a un nuovo comando |

L'indice μ delle sezioni precedenti è μ_evento. Nelle applicazioni senza input continui
(esperimenti 01–06) μ_giro vale 100%.

Una sottigliezza: **i neuroni scritti a richiesta sono memoria tra un evento e l'altro**.
Il loro valore resta finché il prossimo evento non lo sostituisce, a meno che la rete stessa
non lo cambi. I neuroni scritti in continuo invece non sono mai memoria: il mondo li
riscrive a ogni giro.

### 7.2 Proposizioni

**P8 – Riflesso puro (dimostrata).** Se ι_c = 1, cioè il mondo riscrive a ogni giro un taglio
completo, la rete non ha memoria nemmeno tra un giro e l'altro. Ogni uscita dipende solo
dall'input del giro precedente: la rete chiusa si comporta come una rete feedforward, come
un riflesso.

**P9 – Il tempo entra solo dagli input continui (argomentata).** Una rete deterministica che
non riceve input continui non può distinguere un clock veloce da uno lento. Per avere un
comportamento stabile nel tempo reale le serve almeno un neurone in I_c che porti
l'informazione sul tempo: un cronometro, un timer a decadimento o un sensore.

**P10 – Coordinate additive (argomentata, esperimento 07).** Con sole somme pesate e
attivazioni fisse, un DT continuo si può solo sommare allo stato. L'indipendenza dal clock
richiede quindi una parte di stato in coordinate in cui il tempo è una traslazione, come la
fase per un oscillatore.

### 7.3 Il quadro completo di un'applicazione

Un'applicazione di una rete chiusa si descrive ora con:

| Asse | Domanda | Valori |
|---|---|---|
| Tempo d'uso | il prodotto è un racconto finito o un funzionamento continuo? | troncabile · perpetua |
| Scrittura | quanta parte dello stato riscrive il mondo, e quando? | ι_c continuo · ι_d a richiesta |
| Lettura | quanta parte leggiamo? | ω, e la sovrapposizione σ con le parti scritte |
| Memoria | cosa sopravvive? | μ_giro, μ_evento, divisa in visibile e latente |

| Esperimento | Tempo d'uso | ι_c | ι_d | μ_giro | μ_evento |
|---|---|---|---|---|---|
| 04 labirinto | troncabile | 0 | 100% | 100% | 0 |
| 05 labirinto con chiave, C1 | troncabile | 0 | 99,5% | 100% | 0,5% |
| 06 memoria dei numeri | troncabile | 0 | 9% | 100% | 91% |
| 07 sinusoide con tempo | perpetua | 33% (DT) | 0 | 67% | 67% |
| proposta: sinusoide con frequenza a richiesta | perpetua | DT | frequenza | alta | alta |
