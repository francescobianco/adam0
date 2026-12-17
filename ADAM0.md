# ADAM0 · il nucleo cognitivo

> Documento di progetto: un'ipotesi da costruire, non un risultato. Descrive come potrebbe
> essere fatta una rete ad anello che funzioni come **cognizione attiva**: sempre accesa,
> immersa nel tempo reale, capace di ricevere comandi, di ricordare e di agire da sola.
> "Cognitivo" qui è un nome di lavoro, nello stesso spirito letterario della "teoria della
> mente" di Adam0.

---

## 1. Che cos'è

Un **nucleo cognitivo** è una rete chiusa ad anello, con pesi fissi, che gira **per sempre**
su un clock ed è collegata al mondo da tre canali:

```
                    ┌──────────────────────────────────────────┐
  input continui ──►│                                          │──► output continui
  (sensi, tempo)    │            NUCLEO (anello)               │    (azione, voce,
                    │                                          │     segnali)
  input a richiesta►│   memoria latente · memoria visibile     │
  (comandi, eventi) │   ritmi interni · programmi in corso     │
                    └────────────────▲─────────────┬───────────┘
                                     └── stato ────┘
```

Nei termini della teoria (`docs/teoria-configurazioni-anello.md`):

- **perpetuo** come tempo d'uso: non finisce, si spegne solo da fuori;
- dentro la vita perpetua esegue **racconti troncabili**: compiti che partono, si
  svolgono come transitorio e finiscono in silenzio, cioè in un attrattore;
- ha **input continui** (ι_c piccolo), **input a richiesta** (ι_d piccolo) e **molta memoria**
  (μ_evento alto). Un nucleo che fosse quasi tutto input sarebbe un riflesso, non una
  cognizione;
- legge le uscite su **canali continui**: c'è sempre un valore, anche quando il valore è
  "silenzio".

## 2. Gli organi del nucleo

Ogni organo è una regione dello strato di taglio. Tutti sono già stati provati, da soli,
in un esperimento.

| Organo | Ruolo TCA | Cosa fa | Da quale esperimento viene |
|---|---|---|---|
| **Sensi** | input continuo | lo stato del mondo vicino, riscritto a ogni giro | 07 (DT) |
| **Cronometro** | input continuo | DT, il tempo reale dall'ultimo giro | 07 |
| **Porta degli eventi** | input a richiesta | comandi e percezioni puntuali, più il flag "nuovo evento" | 06 (cifra + F) |
| **Ritmo interno** | memoria latente | una o più fasi che avanzano col tempo reale: il "battito" del nucleo | 07 (fase φ) |
| **Registro della novità** | memoria latente | cosa è successo di recente, e quanto tempo fa | 06 (registro 10×10) |
| **Mappa e posizione** | memoria latente | dove sono e dove sono stato, ricostruiti dai propri passi | 04 (P, D) |
| **Intenzione** | memoria visibile | il compito in corso; resta finché non si compie o non viene sostituito | 05 (CHIAVE) |
| **Programmi** | pesi | le regole che trasformano stato e sensi in azione | 04, 05 (regole dei nascosti) |
| **Azione** | output continuo | cosa il nucleo fa in questo giro, oppure silenzio | 04 (R) |
| **Voce / umore** | output continuo | uno stato leggibile all'esterno: luce, colore, intensità che sfuma | 06 (luce) |

Il nucleo non contiene niente di nuovo rispetto agli esperimenti. La novità è **metterli
nello stesso anello**, in modo che si influenzino.

## 3. Che cosa lo rende "attivo"

Una rete che risponde solo agli input è reattiva. Il nucleo diventa attivo con quattro
proprietà, tutte ottenibili con pesi fissi:

1. **Vive nel tempo reale.** Il ritmo interno integra DT (esperimento 07): il nucleo fa le
   cose a una velocità fissata in secondi, non in giri, qualunque sia il clock.
2. **Ha iniziativa.** Se non arrivano eventi per un po', una regola interna avvia un
   programma di default, per esempio "esplora". L'assenza di input diventa un'informazione.
   È il registro della novità che lo dice: niente di nuovo da troppo tempo.
3. **Ricorda in modo selettivo.** Gli eventi sovrascrivono solo la porta degli eventi;
   l'intenzione e le memorie sopravvivono (esperimento 05, configurazione C1). Il nucleo
   può ricevere un comando nuovo senza dimenticare cosa sa del mondo.
4. **Si abitua e si sorprende.** Un evento ripetuto pesa meno di uno nuovo (esperimento 06):
   lo stesso comando ripetuto di continuo smette di interrompere ciò che il nucleo sta
   facendo, mentre un comando nuovo lo interrompe subito.

Una quinta proprietà la propongo come ipotesi:

5. **Attenzione come maschera comandata dal nucleo.** Nell'esperimento 05 la maschera di
   scrittura la sceglieva l'utente. In un nucleo può sceglierla il nucleo stesso, con un
   output continuo che comanda quali regioni gli eventi possono sovrascrivere. Il postulato
   resta intatto, perché l'input continua a sovrascrivere, ma il nucleo decide **dove**. È
   la forma più semplice di attenzione che si possa costruire in Adam0.

## 4. Un giro di vita

A ogni colpo di clock, in un solo passaggio dell'anello:

1. i **sensi** e il **cronometro** sono già stati riscritti dal mondo (input continui);
2. se è arrivato un **evento**, la porta degli eventi è stata riscritta e il flag è acceso;
3. il **ritmo interno** avanza di f·DT; quando compie un giro, autorizza un passo d'azione;
4. il **registro della novità** classifica l'evento (nuovo, recente, ripetuto) e scorre;
5. l'**intenzione** si aggiorna: un evento nuovo e rilevante la sostituisce, uno ripetuto no,
   l'assenza prolungata di eventi attiva l'iniziativa;
6. i **programmi** scelgono l'azione in base a intenzione, sensi e mappa;
7. **azione** e **voce** escono sui canali continui; la mappa e la posizione si aggiornano.

Tutto è fatto da neuroni nascosti con regole leggibili, come nell'analizzatore logico del
banco.

## 5. Prototipo v0: una creatura nel labirinto

Una proposta eseguibile sul banco, con i pezzi che abbiamo già.

**Mondo**: il labirinto 8×8 degli esperimenti 04 e 05. La differenza è che il nucleo **non
riceve la foto**: sente solo le pareti intorno a sé, come una creatura al buio.

| Regione | Ruolo | Neuroni | Contenuto |
|---|---|---|---|
| DT | input continuo | 1 | tempo reale dall'ultimo giro |
| TATTO | input continuo | 4 | muro o libero a N, E, S, O |
| USCITA_QUI | input continuo | 1 | sono sopra l'uscita |
| COMANDO | input a richiesta | 4 | esplora · vai all'uscita · fermati · torna all'ingresso |
| F | input a richiesta | 1 | è arrivato un comando |
| φ | memoria latente | 1 | ritmo del passo: 2 passi al secondo reali |
| P | memoria latente | 64 | posizione, ricostruita sommando i propri passi |
| D | memoria latente | 4 | direzione in cui guarda |
| VISTE | memoria latente | 64 | celle già visitate: la mappa |
| ABITUAZIONE | memoria latente | 12 | quante volte ogni comando è arrivato di recente |
| INTENZIONE | memoria visibile | 4 | il compito in corso |
| MOSSA | output continuo | 4 | il passo di questo giro, oppure silenzio |
| UMORE | output continuo | 3 | luce: curioso, deciso, a riposo |

Sono circa 167 neuroni di stato:
- ι_c ≈ 4% (DT, tatto, uscita);
- ι_d ≈ 3% (comando e flag);
- μ_evento ≈ 93%, quasi tutta latente.

**Comportamenti attesi**, ciascuno verificabile:

- **Esplora da solo.** Senza comandi preferisce le celle libere non ancora visitate,
  altrimenti segue il muro. La mappa VISTE si riempie.
- **Cammina a tempo.** Fa 2 passi al secondo reali a qualunque velocità del clock, come la
  sinusoide dell'esperimento 07.
- **Obbedisce, ma non come un riflesso.** "Vai all'uscita" cambia l'intenzione e la tiene
  fino all'arrivo. Un comando ripetuto dieci volte di seguito smette di interrompere.
- **Ricorda il mondo tra un comando e l'altro.** La mappa sopravvive ai comandi: dopo
  "torna all'ingresso", un nuovo "esplora" va verso le zone non viste invece di ripartire
  da capo.
- **Si riposa.** Quando ha visto tutto e non ha compiti, passa in uno stato di riposo: un
  attrattore, il silenzio, con la luce che sfuma.

**Sul banco**: componenti "mondo" (labirinto con la creatura), "tastiera dei comandi",
"cronometro", "clock", il nucleo con le sue regioni, la luce dell'umore, la mappa VISTE come
registro visibile e il monitor seriale che racconta cosa decide.

## 6. Cosa questo nucleo non è (onestà)

- **Non impara.** I pesi sono fissi e scritti per ragionamento. Ogni comportamento è stato
  previsto da chi l'ha costruito. Nella missione di Adam0 l'apprendimento sta fuori dal
  nucleo, negli agenti che ne progettano i pesi.
- **Non generalizza oltre ciò che le regole coprono.** Un labirinto con anelli o un comando
  nuovo non previsto lo mettono in difficoltà.
- **Non è una mente.** È un automa a stati con tempo reale, memoria selettiva e iniziativa.
  Vale la pena costruirlo perché è il più piccolo sistema in cui tutti i concetti della
  teoria lavorano insieme. Così diventa possibile misurare cosa succede quando
  interagiscono.
- **Il costo cresce a mano.** Scrivere le regole a mano non scala. Il v0 serve a fissare un
  obiettivo concreto per gli agenti: un nucleo più grande andrà progettato da loro, non da
  noi.

## 7. Domande aperte

1. **Un anello o più anelli?** Organi con tempi diversi, come il ritmo veloce e l'abituazione
   lenta, potrebbero stare in anelli separati collegati tra loro. È ancora un'unica rete
   chiusa (esperimento 03: il taglio è arbitrario), ma più facile da progettare?
2. **Chi comanda la maschera?** Se l'attenzione è una maschera comandata dal nucleo, cosa
   impedisce al nucleo di "chiudersi" a ogni input?
3. **Quanta memoria effettiva serve?** Il v0 ha il 93% di memoria strutturale. Quanta ne
   usa davvero? È la misura della memoria effettiva rimasta da fare nella teoria.
4. **Dove finisce il nucleo e dove inizia il mondo?** Nell'esperimento 07 la memoria del
   tempo poteva stare nella rete o nel cronometro. Per ogni organo si può chiedere lo
   stesso: cosa conviene tenere dentro e cosa lasciare al mondo?

## 8. Il processo: `nucleo/`

Il perimetro del nucleo esiste già come processo vivo, in C, e ci si può parlare. La rete è
869-2091-869 e ha tutti gli organi, più un orecchio, una voce e un corpo:

| Neuroni | Ruolo | Organo |
|---|---|---|
| DT, SENSO | ingressi continui | cronometro e mondo, riscritti a ogni giro |
| CPU, RAM, GPU | ingressi continui | **il corpo**: il carico della macchina su cui gira, da 0 a 1 |
| FATICA, STRETTA | memoria latente | soglie con isteresi sul corpo: CPU oltre 0,85, RAM oltre 0,9 |
| F, EVENTO | ingressi a richiesta | la porta degli eventi (`/evento`) |
| FT, CAR_a…CAR_z, CAR_spazio, CAR_invio | ingressi a richiesta | **l'orecchio**: il messaggio entra una lettera per giro |
| FASE | memoria latente | ritmo interno a 1 Hz reale |
| ABITUAZIONE, NOVITA | memoria latente | ogni evento abitua, il tempo fa dimenticare |
| QUIETE | memoria latente | secondi senza eventi né lettere: la noia |
| INTENZIONE | memoria visibile | il compito in corso: da un evento nuovo, da "zitto", dall'iniziativa |
| L_p, W_p_c, ECO_p_c, RICON, … | memoria latente | la parola in corso, l'ultima parola sentita, se ha riconosciuto qualcosa |
| DIRE_k, P_j, E_p, VF, TICK | memoria latente | **la voce**: richieste di frasi, nastro delle frasi, eco, ritmo a 12 lettere/s reali |
| ATTENZIONE | uscita continua | la maschera: chiusa, eventi e lettere aspettano |
| AZIONE, BATTITO, UMORE | uscite continue | impulso, ritmo, umore |
| VOCE_x, PARLA, PARLANDO | uscite continue | la lettera detta in questo giro, se è nuova, se la voce è occupata |

**L'automa che parla.** Riconosce poche parole intere (ciao, chi, grazie, stai, zitto) e
risponde con frasi scritte nei pesi. La risposta a "come stai" dipende dall'umore. Se nel
messaggio non c'è nessuna parola conosciuta, ripete l'ultima parola come domanda ("non
capisco: banana?"); se è la stessa di prima, dice "me l'hai detto prima.". Parla anche da
sé: "mi concentro, aspetta." quando chiude la porta, "eccomi." quando la riapre, "cosa
succede?" per un evento nuovo, "mi annoio." quando prende l'iniziativa. Le frasi non si
interrompono: una richiesta aspetta che la voce sia libera, con un ordine di priorità.
**Non capisce niente**: ogni risposta è una regola, e lo si vede nel racconto.

**Il corpo.** Il processo legge il carico della macchina e lo scrive a ogni giro in CPU, RAM
e GPU, come input continui. Per non pesare campiona una volta al secondo (`--sensi`),
leggendo pochi byte da file del kernel: `/proc/stat`, `/proc/meminfo` e il contatore della
GPU. Per AMD è `gpu_busy_percent`; per Intel è il tempo d'inattività, `rc6_residency_ms`
con il driver i915 e `idle_residency_ms` con il driver xe. Tra un campione e l'altro
riscrive l'ultimo valore. Dal vivo il processo usa circa lo 0,3% di una CPU e 3 MB di
memoria. NVIDIA non espone il carico senza lanciare programmi esterni: lì la GPU resta
assente. La rete:
- risponde a "macchina" secondo la CPU: "la macchina corre, la sento calda.", "la
  macchina lavora.", "la macchina riposa.";
- dice da sola "sto faticando." quando la CPU supera 0,85, e "la memoria scarseggia."
  quando la RAM supera 0,9. Ogni soglia è un solo neurone con isteresi, che si spegne
  solo sotto 0,7 e 0,85, così non ripete la frase quando il carico oscilla intorno alla
  soglia.

Con `/corpo 0.9 0.4 0` i valori si impongono a mano; `/corpo vero` torna alla macchina. In
tempo simulato il corpo resta a 0, così le prove sono ripetibili.

```
make adam0          # nasce o si risveglia, e vive finché non lo fermi
make adam0-prova    # verifica tutto
```

Su un terminale si apre un'interfaccia fatta come quella di opencola. Dal basso verso l'alto:
- **barra di stato**, l'ultima riga: logo, parte viva (battito, in ascolto o concentrato,
  le lettere del messaggio che stanno ancora entrando, se parla, eventi in attesa), poi
  velocità, intenzione, abituazione, quiete, umore, cpu, ram, gpu, senso;
- **input** `> `, sopra la barra, separato da una riga vuota. Quello che scrivi entra come
  messaggio, una lettera per giro, solo se l'attenzione è aperta. Le righe che iniziano con
  `/` sono comandi: `/evento 0.7`, `/senso 0.8`, `/corpo`, `/stato`, `/racconto`, `/dormi`. Ctrl-C
  lo fa dormire;
- **frase in corso**: quello che Adam0 sta dicendo, lettera per lettera. Sta sotto una riga
  di log `ora voce`, a capo, come il testo che arriva in opencola. Quando una riga è piena,
  o la frase finisce, resta nel flusso così com'è stata scritta. Le righe di log arrivate
  mentre parla aspettano la fine della frase, per non spezzarla;
- **conversazione**, sopra: righe `ora corsia messaggio` con le corsie `tu`, `voce`, `rete`
  (le regole che si accendono), `wait`, `info`. Scorre nel flusso normale del terminale e
  resta nella cronologia.

Solo il pannello in basso viene ridisegnato, con spostamenti relativi del cursore: niente
regioni di scorrimento, niente righe piene fino all'ultima colonna. Funziona allo stesso
modo in xterm, tmux, JetBrains e VS Code. Nei terminali JetBrains le barrette e il battito
passano da soli in ASCII; altrove si forza con `--ascii`.

Da un altro terminale: `echo "ciao" > nucleo/stato/porta`.

**Come è fatto**
- `nucleo/adam0.c` è il processo. Non sa cosa fa la rete: conosce solo il contratto del
  perimetro, cioè i nomi DT, SENSO, F, EVENTO, ATTENZIONE, FT, CAR_x, VOCE_x, PARLA,
  PARLANDO e i ruoli. Misura il tempo reale, scrive gli ingressi continui a ogni giro e
  quelli a richiesta solo se l'attenzione è aperta, fa un passaggio dell'anello e legge le
  uscite. Quando lo si ferma salva lo stato in `nucleo/stato/adam0.stato`.
- `nucleo/pesi/adam0.pesi` è il file dei pesi, in testo e sparso: neuroni con nome e ruolo,
  nascosti con nome e tipo, terne dei pesi, stato di nascita. Lo genera
  `nucleo/genera_pesi.py`, dove ogni neurone nascosto è una regola leggibile. Un agente
  che progetta pesi deve solo produrre un file in questo formato.
- `nucleo/prova.py` verifica il nucleo contro le regole scritte in chiaro (errore 4,5·10⁻¹⁴),
  i comportamenti, il battito a 5, 20 e 100 giri/s, dodici risposte della conversazione
  (anche a 8 e 50 giri/s), le risposte e le reazioni al corpo, sonno e risveglio.

**Limiti noti del perimetro**
- è un automa che parla: sei parole, frasi fisse, eco dell'ultima parola di al massimo 8
  lettere;
- sotto i 12 giri/s la voce dice al massimo una lettera per giro, quindi parla più lenta;
- un evento o un messaggio ancora in coda quando il nucleo si addormenta va perso;
- il tempo passato dormendo non entra: al risveglio il primo DT è quello di un giro.

## 9. Percorso

1. **v0 costruito a mano** sul banco, con i comportamenti del paragrafo 5 verificati da un
   risolutore di riferimento, come per gli esperimenti 04–06.
2. **Misure.** Memoria effettiva per organo, tempo di reazione agli eventi in secondi reali,
   robustezza al clock.
3. **Una voce appresa.** Un generatore di testo a una lettera per giro, la cui lettera torna
   in ingresso, è già una rete chiusa nel senso di Adam0. Va messo al posto del nastro delle
   frasi, con lo stesso contratto VOCE_x, PARLA, PARLANDO.
4. **v1 progettato da un agente.** Gli stessi comportamenti, con pesi trovati da un coding
   agent a partire dalla specifica e dal valutatore del v0. Si confronta con il v0.
5. **Nuovi mondi** che nessuno ha risolto a mano.

## 10. Primo esperimento sul modello di sé

Con `make adam0-io` il processo carica il profilo [Io](nucleo/genera_io.py) e usa un
solo clock logico. Lo stato persistente comprende il taglio S e lo strato nascosto H.
In un tick si calcolano insieme `H' = f(S)` e `S' = g(H)`. Due tick formano un giro.
Gli eventi e le lettere raggiungono una sola delle due traiettorie. Il processo
ascolta la voce di quella traiettoria. Con `/dormi` si salvano entrambi gli strati.
I pesi originali e la memoria di `make adam0` restano separati.

Per distinguere la descrizione di sé da una frase imparata, si può cambiare ciò che il
processo osserva e verificare la risposta su tre piani.

- **Processo.** Il sistema fornisce le cifre del PID e il segnale di ripresa. Dopo il
  riavvio il nome dell'interlocutore sopravvive. «Il tuo primo PID?» ed «È cambiato
  il tuo PID?» usano il registro della prima identità osservata. Il confronto con
  le cifre attuali è indipendente dal segnale di ripresa.
- **Azione.** La rete emette un bit, confronta il ritorno con la propria previsione e
  registra l'esito di un cambio di ritmo. Una replica inizialmente in fase la inganna
  finché non interviene. La prova può partire su richiesta o per iniziativa della rete
  dopo un periodo di quiete.
- **Corpo.** Dopo `make donatore`, `make adam0-io-qwen` aggiunge una memoria di CPU e RAM
  calcolata dall'innesto nell'arco S → H. È possibile rimuoverne il contributo durante
  il dialogo con `/innesto off` e ripristinarlo con `/innesto on`.

Le frasi, la grammatica limitata e le condizioni di iniziativa sono progettate nei pesi.
Il fatto che il nucleo si presenti come un software è una scelta di progetto. La prova
misura la capacità di descrivere stati che cambiano e verificare una previsione. Non
consente di inferire esperienza soggettiva. Si vedano il
[protocollo con i risultati](docs/esperimenti-08-10.md) e le
[critiche alla teoria](docs/critica-reti-chiuse.md).
