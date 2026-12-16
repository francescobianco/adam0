/*
 * adam0 — il processo che dà vita al nucleo cognitivo.
 *
 * Carica una rete chiusa ad anello da un file di pesi e la fa girare per sempre su un clock
 * reale. A ogni giro:
 *
 *   1. misura il tempo reale trascorso (DT) e lo taglia a max_dt;
 *   2. legge i comandi arrivati (tastiera, porta FIFO, copione);
 *   3. scrive gli INGRESSI CONTINUI: DT e SENSO, sempre, a ogni giro;
 *   4. scrive gli INGRESSI A RICHIESTA (F, EVENTO) solo se c'è un evento in attesa
 *      e solo se l'ATTENZIONE, un'uscita del nucleo, tiene aperta la porta;
 *   5. fa un passaggio dell'anello: stato -> nascosti -> stato;
 *   6. emette le USCITE CONTINUE e racconta le regole che si accendono.
 *
 * Il processo non sa cosa fa la rete: conosce solo il contratto del perimetro, cioè i nomi
 * DT, SENSO, F, EVENTO, ATTENZIONE e i ruoli scritti nel file dei pesi. Tutto il resto è
 * dentro i pesi.
 *
 * Quando lo si ferma (Ctrl-C, "dormi", SIGTERM) salva lo stato e si addormenta; al prossimo
 * avvio si risveglia con la memoria di prima.
 *
 *   cc -O2 -Wall -o adam0 adam0.c -lm
 *   ./adam0 --aiuto
 */
#define _GNU_SOURCE
#include <ctype.h>
#include <errno.h>
#include <fcntl.h>
#include <math.h>
#include <poll.h>
#include <signal.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

/* ------------------------------------------------------------------ utilità */

static void muori(const char *fmt, ...)
{
    va_list ap;
    va_start(ap, fmt);
    fputs("adam0: ", stderr);
    vfprintf(stderr, fmt, ap);
    fputc('\n', stderr);
    va_end(ap);
    exit(1);
}

static void *alloca_zero(size_t n, size_t sz)
{
    void *p = calloc(n ? n : 1, sz);
    if (!p) muori("memoria esaurita");
    return p;
}

static double adesso(void)
{
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + ts.tv_nsec * 1e-9;
}

/* ------------------------------------------------------------------ la rete */

enum { R_CONT, R_DEM, R_LAT, R_VIS, R_OUT, N_RUOLI };
static const char *RUOLI[N_RUOLI] = {
    "ingresso_continuo", "ingresso_a_richiesta", "memoria_latente", "memoria_visibile", "uscita_continua"};

typedef struct {
    int n, h;
    char (*nome)[32];
    int *ruolo;
    char (*hnome)[48];
    int *step, *narra;
    double *W1, *b1, *W2, *b2, *nascita;
    double max_dt;
} Rete;

static int leggi_tok(FILE *f, char *buf, size_t cap)
{
    int c;
    for (;;) {
        c = fgetc(f);
        if (c == EOF) return 0;
        if (c == '#') {
            while ((c = fgetc(f)) != EOF && c != '\n') {}
            continue;
        }
        if (!isspace(c)) break;
    }
    size_t i = 0;
    do {
        if (i + 1 < cap) buf[i++] = (char)c;
        c = fgetc(f);
    } while (c != EOF && !isspace(c));
    buf[i] = 0;
    return 1;
}

static double leggi_num(FILE *f, const char *cosa)
{
    char b[64], *fine;
    if (!leggi_tok(f, b, sizeof b)) muori("file dei pesi troncato: mancava %s", cosa);
    double v = strtod(b, &fine);
    if (*fine || fine == b) muori("file dei pesi: numero atteso per %s, trovato '%s'", cosa, b);
    return v;
}

static void aspetta(FILE *f, const char *parola)
{
    char b[64];
    if (!leggi_tok(f, b, sizeof b) || strcmp(b, parola))
        muori("file dei pesi: atteso '%s'", parola);
}

static void leggi_vettore(FILE *f, double *v, size_t k, const char *cosa)
{
    for (size_t i = 0; i < k; i++) v[i] = leggi_num(f, cosa);
}

static void carica_pesi(const char *percorso, Rete *r)
{
    FILE *f = fopen(percorso, "r");
    if (!f) muori("non riesco ad aprire i pesi '%s': %s", percorso, strerror(errno));
    char b[64];
    memset(r, 0, sizeof *r);
    aspetta(f, "ADAM0-PESI");
    if ((int)leggi_num(f, "versione") != 1) muori("versione dei pesi non supportata");

    aspetta(f, "STATO");
    r->n = (int)leggi_num(f, "dimensione dello stato");
    if (r->n <= 0 || r->n > 100000) muori("dimensione dello stato non valida");
    r->nome = alloca_zero(r->n, sizeof *r->nome);
    r->ruolo = alloca_zero(r->n, sizeof *r->ruolo);
    for (int i = 0; i < r->n; i++) {
        leggi_num(f, "indice");
        if (!leggi_tok(f, r->nome[i], sizeof r->nome[i])) muori("nome del neurone %d mancante", i);
        if (!leggi_tok(f, b, sizeof b)) muori("ruolo del neurone %d mancante", i);
        r->ruolo[i] = -1;
        for (int k = 0; k < N_RUOLI; k++)
            if (!strcmp(b, RUOLI[k])) r->ruolo[i] = k;
        if (r->ruolo[i] < 0) muori("ruolo sconosciuto '%s' per %s", b, r->nome[i]);
    }

    aspetta(f, "NASCOSTI");
    r->h = (int)leggi_num(f, "numero di nascosti");
    if (r->h <= 0 || r->h > 10000000) muori("numero di nascosti non valido");
    r->hnome = alloca_zero(r->h, sizeof *r->hnome);
    r->step = alloca_zero(r->h, sizeof *r->step);
    r->narra = alloca_zero(r->h, sizeof *r->narra);
    for (int j = 0; j < r->h; j++) {
        leggi_num(f, "indice");
        if (!leggi_tok(f, b, sizeof b)) muori("tipo del nascosto %d mancante", j);
        if (!strcmp(b, "relu")) r->step[j] = 0;
        else if (!strcmp(b, "step")) r->step[j] = 1;
        else muori("tipo di nascosto sconosciuto '%s'", b);
        if (!leggi_tok(f, r->hnome[j], sizeof r->hnome[j])) muori("nome del nascosto %d mancante", j);
        r->narra[j] = (int)leggi_num(f, "narra");
    }

    size_t nh = (size_t)r->n * r->h;
    r->W1 = alloca_zero(nh, sizeof(double));
    r->b1 = alloca_zero(r->h, sizeof(double));
    r->W2 = alloca_zero(nh, sizeof(double));
    r->b2 = alloca_zero(r->n, sizeof(double));
    r->nascita = alloca_zero(r->n, sizeof(double));
    aspetta(f, "W1"); leggi_vettore(f, r->W1, nh, "W1");
    aspetta(f, "B1"); leggi_vettore(f, r->b1, r->h, "B1");
    aspetta(f, "W2"); leggi_vettore(f, r->W2, nh, "W2");
    aspetta(f, "B2"); leggi_vettore(f, r->b2, r->n, "B2");
    aspetta(f, "NASCITA"); leggi_vettore(f, r->nascita, r->n, "NASCITA");

    r->max_dt = 2.0;
    for (;;) {
        if (!leggi_tok(f, b, sizeof b)) muori("file dei pesi senza FINE");
        if (!strcmp(b, "FINE")) break;
        if (strcmp(b, "PARAMETRO")) muori("parola inattesa '%s' nel file dei pesi", b);
        char nome[64];
        if (!leggi_tok(f, nome, sizeof nome)) muori("parametro senza nome");
        double v = leggi_num(f, nome);
        if (!strcmp(nome, "max_dt")) r->max_dt = v;
    }
    fclose(f);
}

static int trova(const Rete *r, const char *nome, int ruolo)
{
    for (int i = 0; i < r->n; i++)
        if (!strcmp(r->nome[i], nome)) {
            if (r->ruolo[i] != ruolo)
                muori("il neurone %s deve avere ruolo %s", nome, RUOLI[ruolo]);
            return i;
        }
    muori("il perimetro richiede un neurone %s (%s)", nome, RUOLI[ruolo]);
    return -1;
}

/* Un giro dell'anello: s -> h -> s2. */
static void passo(const Rete *r, const double *s, double *h, double *s2)
{
    for (int j = 0; j < r->h; j++) {
        const double *w = r->W1 + (size_t)j * r->n;
        double a = r->b1[j];
        for (int i = 0; i < r->n; i++) a += w[i] * s[i];
        h[j] = r->step[j] ? (a > 0 ? 1.0 : 0.0) : (a > 0 ? a : 0.0);
    }
    for (int i = 0; i < r->n; i++) {
        const double *w = r->W2 + (size_t)i * r->h;
        double a = r->b2[i];
        for (int j = 0; j < r->h; j++) a += w[j] * h[j];
        s2[i] = a;
    }
}

/* ------------------------------------------------------------------ sonno e risveglio */

static int carica_stato(const char *percorso, const Rete *r, double *s)
{
    FILE *f = fopen(percorso, "r");
    if (!f) return 0;
    char b[64];
    int ok = leggi_tok(f, b, sizeof b) && !strcmp(b, "ADAM0-STATO") && leggi_tok(f, b, sizeof b) &&
             !strcmp(b, "1") && leggi_tok(f, b, sizeof b) && atoi(b) == r->n;
    for (int i = 0; ok && i < r->n; i++) {
        char *fine;
        ok = leggi_tok(f, b, sizeof b);
        if (ok) {
            s[i] = strtod(b, &fine);
            ok = *fine == 0;
        }
    }
    fclose(f);
    if (!ok) muori("stato '%s' illeggibile o di un'altra rete: spostalo o usa --rinasci", percorso);
    return 1;
}

static void salva_stato(const char *percorso, const Rete *r, const double *s)
{
    char tmp[4096];
    snprintf(tmp, sizeof tmp, "%s.tmp", percorso);
    FILE *f = fopen(tmp, "w");
    if (!f) {
        fprintf(stderr, "adam0: non riesco a salvare lo stato in '%s': %s\n", percorso, strerror(errno));
        return;
    }
    fprintf(f, "ADAM0-STATO 1 %d\n", r->n);
    for (int i = 0; i < r->n; i++) fprintf(f, "%.17g # %s\n", s[i], r->nome[i]);
    fclose(f);
    if (rename(tmp, percorso)) fprintf(stderr, "adam0: rename fallito: %s\n", strerror(errno));
}

/* ------------------------------------------------------------------ il mondo */

typedef struct {
    double senso;      /* valore che il mondo riscrive in SENSO a ogni giro */
    int attesa;        /* c'è un evento che aspetta la porta aperta */
    double evento;
    int avvisato;      /* già detto che l'evento aspetta */
    int stampa_stato;
} Mondo;

static volatile sig_atomic_t fermati = 0;
static void al_segnale(int sig) { (void)sig; fermati = 1; }

static double t_sim = 0; /* tempo dell'anello, per le righe del racconto */
static int traccia = 0;

static void racconta(const char *fmt, ...)
{
    va_list ap;
    va_start(ap, fmt);
    printf(traccia ? "# [%8.2f s] " : "[%8.2f s] ", t_sim);
    vprintf(fmt, ap);
    putchar('\n');
    fflush(stdout);
    va_end(ap);
}

static double taglia01(double x) { return x < 0 ? 0 : x > 1 ? 1 : x; }

static void comando(Mondo *m, char *riga)
{
    while (isspace((unsigned char)*riga)) riga++;
    char *e = riga + strlen(riga);
    while (e > riga && isspace((unsigned char)e[-1])) *--e = 0;
    if (!*riga) return;
    char parola[32] = "";
    double x = NAN;
    int k = sscanf(riga, "%31s %lf", parola, &x);
    if (!strcmp(parola, "evento") || !strcmp(parola, "e")) {
        double v = k == 2 ? taglia01(x) : 1.0;
        if (v <= 0) { racconta("un evento d'intensità 0 non è un evento"); return; }
        if (m->attesa) racconta("porta: l'evento %.2f sostituisce quello in attesa", m->evento);
        m->attesa = 1;
        m->evento = v;
        m->avvisato = 0;
    } else if (!strcmp(parola, "senso") || !strcmp(parola, "s")) {
        if (k != 2) { racconta("uso: senso <0..1>"); return; }
        m->senso = taglia01(x);
        racconta("mondo: SENSO = %.2f, riscritto a ogni giro", m->senso);
    } else if (!strcmp(parola, "stato")) {
        m->stampa_stato = 1;
    } else if (!strcmp(parola, "dormi") || !strcmp(parola, "esci")) {
        fermati = 1;
    } else if (!strcmp(parola, "aiuto") || !strcmp(parola, "?")) {
        racconta("comandi: evento [0..1] · senso <0..1> · stato · dormi");
    } else {
        racconta("comando sconosciuto: %s (scrivi aiuto)", riga);
    }
}

/* Lettura a righe, senza bloccare, da un descrittore (tastiera o FIFO). */
typedef struct { int fd; char buf[1024]; size_t len; int vivo; } Porta;

static void leggi_porta(Porta *p, Mondo *m)
{
    if (!p->vivo) return;
    struct pollfd pf = {p->fd, POLLIN, 0};
    while (poll(&pf, 1, 0) > 0 && (pf.revents & (POLLIN | POLLHUP))) {
        ssize_t k = read(p->fd, p->buf + p->len, sizeof p->buf - 1 - p->len);
        if (k <= 0) {
            if (k < 0 && (errno == EAGAIN || errno == EINTR)) return;
            p->vivo = 0;   /* fine dell'ingresso: il nucleo continua a vivere senza */
            return;
        }
        p->len += (size_t)k;
        p->buf[p->len] = 0;
        char *inizio = p->buf, *nl;
        while ((nl = strchr(inizio, '\n'))) {
            *nl = 0;
            comando(m, inizio);
            inizio = nl + 1;
        }
        p->len = strlen(inizio);
        memmove(p->buf, inizio, p->len + 1);
        if (p->len >= sizeof p->buf - 1) p->len = 0; /* riga troppo lunga: scartata */
    }
}

typedef struct { long giro; char testo[128]; } Battuta;

static Battuta *leggi_copione(const char *percorso, int *quante)
{
    FILE *f = fopen(percorso, "r");
    if (!f) muori("non riesco ad aprire il copione '%s'", percorso);
    Battuta *v = NULL;
    int n = 0, cap = 0;
    char riga[256];
    while (fgets(riga, sizeof riga, f)) {
        char *p = riga;
        while (isspace((unsigned char)*p)) p++;
        if (!*p || *p == '#') continue;
        long g;
        int off;
        if (sscanf(p, "%ld %n", &g, &off) != 1) muori("copione: riga senza giro: %s", riga);
        if (n == cap) {
            cap = cap ? 2 * cap : 16;
            v = realloc(v, cap * sizeof *v);
            if (!v) muori("memoria esaurita");
        }
        v[n].giro = g;
        snprintf(v[n].testo, sizeof v[n].testo, "%s", p + off);
        n++;
    }
    fclose(f);
    *quante = n;
    return v;
}

/* ------------------------------------------------------------------ main */

static void aiuto(void)
{
    puts("adam0 — dà vita al nucleo cognitivo: una rete chiusa che gira per sempre.\n"
         "\n"
         "uso: adam0 [opzioni]\n"
         "  --pesi FILE        file dei pesi (predefinito pesi/adam0.pesi)\n"
         "  --stato FILE       dove dorme la memoria (predefinito stato/adam0.stato)\n"
         "  --rinasci          ignora la memoria salvata e riparte dalla nascita\n"
         "  --hz X             velocità del clock in giri al secondo (predefinito 20)\n"
         "  --stampa X         righe di uscita continua al secondo (predefinito 2, 0 = mai)\n"
         "  --porta FIFO       accetta comandi anche da una FIFO (la crea se manca)\n"
         "  --uscite FILE      riscrive le uscite continue in un file a ogni riga stampata\n"
         "  --copione FILE     comandi da eseguire a giri stabiliti: \"<giro> <comando>\"\n"
         "  --dt-simulato X    non usa l'orologio: ogni giro dura X secondi, senza attese\n"
         "  --giri N           si addormenta dopo N giri\n"
         "  --traccia          stampa lo stato completo a ogni giro (righe 'T')\n"
         "\n"
         "comandi (tastiera, FIFO o copione):\n"
         "  evento [x]   un evento d'intensità x in (0,1]: entra se l'ATTENZIONE è aperta\n"
         "  senso x      il valore che il mondo riscrive a ogni giro in SENSO\n"
         "  stato        stampa tutto lo strato di taglio\n"
         "  dormi        salva la memoria ed esce (anche Ctrl-C)");
}

int main(int argc, char **argv)
{
    const char *f_pesi = "pesi/adam0.pesi", *f_stato = "stato/adam0.stato", *f_porta = NULL;
    const char *f_uscite = NULL, *f_copione = NULL;
    double hz = 20, stampa = 2, dt_sim = 0;
    long giri_max = -1;
    int rinasci = 0;

    for (int i = 1; i < argc; i++) {
        const char *a = argv[i];
#define VAL() (i + 1 < argc ? argv[++i] : (muori("%s vuole un valore", a), ""))
        if (!strcmp(a, "--pesi")) f_pesi = VAL();
        else if (!strcmp(a, "--stato")) f_stato = VAL();
        else if (!strcmp(a, "--rinasci")) rinasci = 1;
        else if (!strcmp(a, "--hz")) hz = atof(VAL());
        else if (!strcmp(a, "--stampa")) stampa = atof(VAL());
        else if (!strcmp(a, "--porta")) f_porta = VAL();
        else if (!strcmp(a, "--uscite")) f_uscite = VAL();
        else if (!strcmp(a, "--copione")) f_copione = VAL();
        else if (!strcmp(a, "--dt-simulato")) dt_sim = atof(VAL());
        else if (!strcmp(a, "--giri")) giri_max = atol(VAL());
        else if (!strcmp(a, "--traccia")) traccia = 1;
        else if (!strcmp(a, "--aiuto") || !strcmp(a, "-h") || !strcmp(a, "--help")) { aiuto(); return 0; }
        else muori("opzione sconosciuta %s (prova --aiuto)", a);
#undef VAL
    }
    if (hz <= 0) muori("--hz deve essere positivo");

    Rete r;
    carica_pesi(f_pesi, &r);
    const int iDT = trova(&r, "DT", R_CONT), iSENSO = trova(&r, "SENSO", R_CONT);
    const int iF = trova(&r, "F", R_DEM), iEV = trova(&r, "EVENTO", R_DEM);
    const int iATT = trova(&r, "ATTENZIONE", R_OUT);

    double *s = alloca_zero(r.n, sizeof *s), *s2 = alloca_zero(r.n, sizeof *s2);
    double *h = alloca_zero(r.h, sizeof *h), *hprec = alloca_zero(r.h, sizeof *hprec);

    /* Configurazione d'anello: le percentuali della teoria. */
    int conta[N_RUOLI] = {0};
    for (int i = 0; i < r.n; i++) conta[r.ruolo[i]]++;
    double n = r.n;
    printf("%sAdam0 · rete chiusa %d-%d-%d · ingressi continui %.0f%% · a richiesta %.0f%% · "
           "memoria tra i giri %.0f%% · tra gli eventi %.0f%% · uscite continue %.0f%%\n",
           traccia ? "# " : "", r.n, r.h, r.n, 100 * conta[R_CONT] / n, 100 * conta[R_DEM] / n,
           100 * (1 - conta[R_CONT] / n), 100 * (1 - (conta[R_CONT] + conta[R_DEM]) / n), 100 * conta[R_OUT] / n);

    if (!rinasci && carica_stato(f_stato, &r, s)) {
        racconta("si risveglia: la memoria di prima è in %s", f_stato);
    } else {
        memcpy(s, r.nascita, r.n * sizeof *s);
        racconta("nasce: stato iniziale dal file dei pesi");
    }

    Mondo m = {0};
    Porta tastiera = {STDIN_FILENO, "", 0, 1}, porta = {-1, "", 0, 0};
    fcntl(STDIN_FILENO, F_SETFL, fcntl(STDIN_FILENO, F_GETFL) | O_NONBLOCK);
    if (f_porta) {
        if (mkfifo(f_porta, 0600) && errno != EEXIST) muori("mkfifo %s: %s", f_porta, strerror(errno));
        porta.fd = open(f_porta, O_RDWR | O_NONBLOCK); /* RDWR: la FIFO non va mai in EOF */
        if (porta.fd < 0) muori("non riesco ad aprire la porta %s: %s", f_porta, strerror(errno));
        porta.vivo = 1;
        racconta("porta aperta: echo \"evento 0.7\" > %s", f_porta);
    }
    int nb = 0;
    Battuta *copione = f_copione ? leggi_copione(f_copione, &nb) : NULL;

    struct sigaction sa = {0};
    sa.sa_handler = al_segnale;
    sigaction(SIGINT, &sa, NULL);
    sigaction(SIGTERM, &sa, NULL);

    const double periodo = 1.0 / hz;
    double t_prec = adesso(), scadenza = t_prec + periodo, t_stampa = 0, t_ult = 0;
    long g_ult = 0;
    long giro = 0;
    if (!traccia && stampa > 0 && dt_sim <= 0)
        racconta("vive a %.0f giri/s. Comandi: evento [0..1] · senso <0..1> · stato · dormi", hz);

    while (!fermati && (giri_max < 0 || giro < giri_max)) {
        /* 1. tempo reale */
        double dt;
        if (dt_sim > 0) {
            dt = dt_sim;
        } else {
            double ora = adesso();
            dt = ora - t_prec;
            t_prec = ora;
        }
        if (dt < 0) dt = 0;
        if (dt > r.max_dt) dt = r.max_dt;
        giro++;
        t_sim += dt;

        /* 2. comandi */
        leggi_porta(&tastiera, &m);
        leggi_porta(&porta, &m);
        for (int b = 0; b < nb; b++)
            if (copione[b].giro == giro) comando(&m, copione[b].testo);

        /* 3. ingressi continui */
        s[iDT] = dt;
        s[iSENSO] = m.senso;

        /* 4. ingressi a richiesta, attraverso la maschera dell'attenzione */
        if (m.attesa) {
            if (s[iATT] >= 0.5) {
                s[iF] = 1.0;
                s[iEV] = m.evento;
                m.attesa = 0;
                racconta("porta: entra l'evento %.2f", m.evento);
            } else if (!m.avvisato) {
                m.avvisato = 1;
                racconta("porta: l'evento %.2f aspetta, l'attenzione è chiusa", m.evento);
            }
        }

        /* 5. un giro dell'anello */
        memcpy(hprec, h, r.h * sizeof *h);
        passo(&r, s, h, s2);
        memcpy(s, s2, r.n * sizeof *s);

        /* 6. racconto delle regole */
        for (int j = 0; j < r.h; j++) {
            if (!r.narra[j]) continue;
            char lab[48];
            snprintf(lab, sizeof lab, "%s", r.hnome[j]);
            for (char *c = lab; *c; c++) if (*c == '_') *c = ' ';
            if (h[j] > 0 && hprec[j] <= 0) racconta("▸ %s", lab);
            else if (r.narra[j] == 2 && h[j] <= 0 && hprec[j] > 0) racconta("◂ fine: %s", lab);
        }

        /* 7. uscite continue */
        if (traccia) {
            printf("T %ld %.6f", giro, t_sim);
            for (int i = 0; i < r.n; i++) printf(" %.17g", s[i]);
            putchar('\n');
        }
        int stampa_ora = m.stampa_stato || (!traccia && stampa > 0 && t_sim >= t_stampa);
        if (stampa_ora) {
            if (t_sim - t_ult >= 0.2) printf("[%8.2f s] %5.1f giri/s │", t_sim, (giro - g_ult) / (t_sim - t_ult));
            else printf("[%8.2f s]     — giri/s │", t_sim);
            int ultimo = -1;
            for (int i = 0; i < r.n; i++) {
                int k = r.ruolo[i];
                if (!(m.stampa_stato || k == R_LAT || k == R_VIS || k == R_OUT)) continue;
                if (ultimo >= 0 && k != ultimo) printf(" │");
                printf(" %s %.2f", r.nome[i], s[i]);
                ultimo = k;
            }
            putchar('\n');
            fflush(stdout);
            if (f_uscite) {
                FILE *fu = fopen(f_uscite, "w");
                if (fu) {
                    fprintf(fu, "t %.3f\n", t_sim);
                    for (int i = 0; i < r.n; i++)
                        if (r.ruolo[i] == R_OUT) fprintf(fu, "%s %.6f\n", r.nome[i], s[i]);
                    fclose(fu);
                }
            }
            if (!m.stampa_stato) {
                g_ult = giro;
                t_ult = t_sim;
                t_stampa = t_sim + 1 / stampa;
            }
            m.stampa_stato = 0;
        }

        /* 8. aspetta il prossimo colpo di clock */
        if (dt_sim <= 0) {
            double ora = adesso();
            if (scadenza > ora) {
                struct timespec ts;
                double att = scadenza - ora;
                ts.tv_sec = (time_t)att;
                ts.tv_nsec = (long)((att - (double)ts.tv_sec) * 1e9);
                while (nanosleep(&ts, &ts) && errno == EINTR && !fermati) {}
                scadenza += periodo;
            } else {
                scadenza = ora + periodo; /* in ritardo: non recupera, riparte */
            }
        }
    }

    /* sonno */
    char cartella[4096];
    snprintf(cartella, sizeof cartella, "%s", f_stato);
    char *barra = strrchr(cartella, '/');
    if (barra) {
        *barra = 0;
        mkdir(cartella, 0755);
    }
    salva_stato(f_stato, &r, s);
    racconta("si addormenta dopo %ld giri: memoria salvata in %s", giro, f_stato);
    return 0;
}
