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

## 6. Misure ed esperimenti proposti

- **Memoria effettiva.** Due storie di input diverse, poi lo stesso nuovo input: quanto
  differiscono le evoluzioni successive, e per quanto tempo. Si confronta con μ.
- **Esperimento 06.** Su reti casuali, la memoria effettiva in funzione di μ, separando
  memoria visibile e latente. Verifica P3 e P4 e misura quanto spesso il tetto μ viene
  raggiunto.
- **Estensione temporale.** La *cadenza*, cioè ogni quanti giri arriva un nuovo input, è un
  quinto parametro naturale della configurazione.
