/*
 * adam0 — il processo che dà vita al nucleo cognitivo.
 *
 * Carica una rete chiusa ad anello da un file di pesi e la fa girare per sempre su un clock
 * reale. A ogni giro:
 *
 *   1. misura il tempo reale trascorso (DT) e lo taglia a max_dt;
 *   2. legge quello che arriva: tastiera, porta FIFO, copione;
 *   3. scrive gli INGRESSI CONTINUI: DT e SENSO, sempre, a ogni giro;
 *   4. scrive gli INGRESSI A RICHIESTA solo se l'ATTENZIONE, un'uscita del nucleo, tiene
 *      aperta la porta: un evento (F, EVENTO) e una lettera del messaggio (FT, CAR_x);
 *   5. fa un passaggio dell'anello (due tick a doppio buffer nel modo sincrono);
 *   6. legge le USCITE CONTINUE: se PARLA è acceso, la lettera di VOCE_x va nella frase;
 *      quando PARLANDO si spegne, la frase è finita.
 *
 * Il profilo Io estende il perimetro con il PID e un filo di ritorno e calcola il
 * registro dell'innesto nell'arco S -> H. Il dialogo è definito nei pesi.
 *
 * Su un terminale apre un'interfaccia: la conversazione scorre in alto, la barra di stato
 * resta in fondo, sotto c'è il prompt. Quello che scrivi entra come messaggio, una lettera
 * per giro; le righe che iniziano con '/' sono comandi.
 *
 * Quando lo si ferma (Ctrl-C, /dormi, SIGTERM) salva lo stato e si addormenta; al prossimo
 * avvio si risveglia con la memoria di prima.
 *
 *   cc -O2 -Wall -o adam0 adam0.c innesto.c -lm
 *   ./adam0 --aiuto
 */
#define _GNU_SOURCE
#include <ctype.h>
#include <glob.h>
#include <errno.h>
#include <fcntl.h>
#include <math.h>
#include <poll.h>
#include <signal.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/ioctl.h>
#include <sys/stat.h>
#include <termios.h>
#include <time.h>
#include <unistd.h>
#include "innesto.h"

/* ------------------------------------------------------------------ utilità */

static void tui_chiudi(void);

static void muori(const char *fmt, ...)
{
    va_list ap;
    tui_chiudi();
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

/* Matrice sparsa per righe. */
typedef struct { int righe; int *inizio, *col; double *val; } Sparsa;

typedef struct {
    int n, h;
    char (*nome)[32];
    int *ruolo;
    char (*hnome)[48];
    int *step, *narra;
    Sparsa W1, W2;
    double *b1, *b2, *nascita;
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

/* Legge "nnz" terne (riga colonna valore) ordinate per riga. */
static void leggi_sparsa(FILE *f, Sparsa *S, int righe, int colonne, const char *cosa)
{
    long nnz = (long)leggi_num(f, cosa);
    if (nnz < 0) muori("%s: numero di pesi non valido", cosa);
    S->righe = righe;
    S->inizio = alloca_zero(righe + 1, sizeof(int));
    S->col = alloca_zero(nnz, sizeof(int));
    S->val = alloca_zero(nnz, sizeof(double));
    int prec = 0;
    for (long k = 0; k < nnz; k++) {
        int i = (int)leggi_num(f, cosa), j = (int)leggi_num(f, cosa);
        double v = leggi_num(f, cosa);
        if (i < prec || i >= righe || j < 0 || j >= colonne) muori("%s: peso fuori posto (%d, %d)", cosa, i, j);
        prec = i;
        S->inizio[i + 1]++;
        S->col[k] = j;
        S->val[k] = v;
    }
    for (int i = 0; i < righe; i++) S->inizio[i + 1] += S->inizio[i];
}

static void carica_pesi(const char *percorso, Rete *r)
{
    FILE *f = fopen(percorso, "r");
    if (!f) muori("non riesco ad aprire i pesi '%s': %s", percorso, strerror(errno));
    char b[64];
    memset(r, 0, sizeof *r);
    aspetta(f, "ADAM0-PESI");
    if ((int)leggi_num(f, "versione") != 2) muori("versione dei pesi non supportata: rigenera con genera_pesi.py");

    aspetta(f, "STATO");
    r->n = (int)leggi_num(f, "dimensione dello stato");
    if (r->n <= 0 || r->n > 1000000) muori("dimensione dello stato non valida");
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

    r->b1 = alloca_zero(r->h, sizeof(double));
    r->b2 = alloca_zero(r->n, sizeof(double));
    r->nascita = alloca_zero(r->n, sizeof(double));
    aspetta(f, "W1"); leggi_sparsa(f, &r->W1, r->h, r->n, "W1");
    aspetta(f, "B1"); leggi_vettore(f, r->b1, r->h, "B1");
    aspetta(f, "W2"); leggi_sparsa(f, &r->W2, r->n, r->h, "W2");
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

static int cerca(const Rete *r, const char *nome)
{
    for (int i = 0; i < r->n; i++)
        if (!strcmp(r->nome[i], nome)) return i;
    return -1;
}

static int trova(const Rete *r, const char *nome, int ruolo, int obbligatorio)
{
    int i = cerca(r, nome);
    if (i < 0) {
        if (obbligatorio) muori("il perimetro richiede un neurone %s (%s)", nome, RUOLI[ruolo]);
        return -1;
    }
    if (r->ruolo[i] != ruolo) muori("il neurone %s deve avere ruolo %s", nome, RUOLI[ruolo]);
    return i;
}

/* Estensione facoltativa del perimetro per l'esperimento 10. */
typedef struct {
    int presente, pid[10], n_pid, ritorno, sonda, ripreso, simulato, sensori, turno;
    int innesto, campione, cpu, ram, evento, m[3], registro[3];
    int filo, attivo, aggancia, replica;
    Innesto *circuito;
} Profilo;

static Profilo IO;

static void prepara_profilo(const Rete *r, const char *file)
{
    IO.presente = cerca(r, "SONDA") >= 0;
    if (!IO.presente) {
        if (file) muori("il trapianto richiede i pesi di adam0-io");
        return;
    }
    char pid[16];
    IO.n_pid = snprintf(pid, sizeof pid, "%ld", (long)getpid());
    if (IO.n_pid < 1 || IO.n_pid > 10) muori("PID fuori intervallo");
    for (int i = 0; i < IO.n_pid; i++) {
        char nome[32];
        snprintf(nome, sizeof nome, "PID_%d_%c", i, pid[i]);
        IO.pid[i] = trova(r, nome, R_CONT, 1);
    }
    IO.ritorno = trova(r, "RITORNO", R_CONT, 1);
    IO.sonda = trova(r, "SONDA", R_OUT, 1);
    IO.ripreso = trova(r, "RIPRESO", R_CONT, 1);
    IO.simulato = trova(r, "SIMULATO", R_CONT, 1);
    IO.sensori = trova(r, "SENSORI", R_CONT, 1);
    IO.turno = trova(r, "TURNO", R_OUT, 1);
    IO.innesto = trova(r, "INNESTO", R_CONT, 1);
    IO.campione = trova(r, "CAMPIONE", R_LAT, 1);
    IO.cpu = trova(r, "CPU", R_CONT, 1);
    IO.ram = trova(r, "RAM", R_CONT, 1);
    IO.evento = trova(r, "F", R_DEM, 1);
    const char *nomi[] = {"MCPU", "MRAM", "MACCORDO"};
    for (int i = 0; i < 3; i++) {
        IO.m[i] = trova(r, nomi[i], R_LAT, 1);
        char nome[48];
        snprintf(nome, sizeof nome, "registro_%s", nomi[i]);
        int j = 0;
        while (j < r->h && strcmp(r->hnome[j], nome)) j++;
        if (j == r->h) muori("neurone nascosto mancante %s", nome);
        IO.registro[i] = j;
    }
    if (file) {
        IO.circuito = innesto_carica(file);
        if (!IO.circuito) muori("cache dell'innesto mancante o incompatibile '%s'", file);
        IO.attivo = 1;
    }
}

static void attiva(const Rete *r, const double *s, double *h)
{
    const Sparsa *A = &r->W1;
    for (int j = 0; j < r->h; j++) {
        double a = r->b1[j];
        for (int k = A->inizio[j]; k < A->inizio[j + 1]; k++) a += A->val[k] * s[A->col[k]];
        h[j] = r->step[j] ? (a > 0 ? 1.0 : 0.0) : (a > 0 ? a : 0.0);
    }
    if (IO.presente) {
        double z[3], prossimo[3];
        for (int i = 0; i < 3; i++) z[i] = s[IO.m[i]];
        innesto_calcola(IO.attivo ? IO.circuito : NULL, s[IO.cpu], s[IO.ram],
                        fmax(s[IO.evento], s[IO.campione]), z, prossimo);
        for (int i = 0; i < 3; i++) h[IO.registro[i]] = prossimo[i];
    }
}

static void ritorna(const Rete *r, const double *h, double *s2)
{
    const Sparsa *B = &r->W2;
    for (int i = 0; i < r->n; i++) {
        double a = r->b2[i];
        for (int k = B->inizio[i]; k < B->inizio[i + 1]; k++) a += B->val[k] * h[B->col[k]];
        s2[i] = a;
    }
}

/* Un tick. Le due destinazioni leggono solo la stessa coppia (s, h). */
static void tick(const Rete *r, const double *s, const double *h, double *s2, double *h2)
{
    attiva(r, s, h2);
    ritorna(r, h, s2);
}

/* ------------------------------------------------------------------ sonno e risveglio */

static int carica_stato(const char *percorso, const Rete *r, double *s, double *h)
{
    FILE *f = fopen(percorso, "r");
    if (!f) {
        if (errno == ENOENT) return 0;
        muori("non riesco a leggere lo stato in '%s': %s", percorso, strerror(errno));
    }
    char b[64];
    int ok = leggi_tok(f, b, sizeof b) && !strcmp(b, "ADAM0-STATO") && leggi_tok(f, b, sizeof b) &&
             !strcmp(b, h ? "2" : "1") && leggi_tok(f, b, sizeof b) && atoi(b) == r->n;
    if (h) ok = ok && leggi_tok(f, b, sizeof b) && atoi(b) == r->h;
    for (int i = 0; ok && i < r->n + (h ? r->h : 0); i++) {
        char *fine;
        ok = leggi_tok(f, b, sizeof b);
        if (ok) {
            double v = strtod(b, &fine);
            ok = *fine == 0 && isfinite(v);
            if (i < r->n) s[i] = v;
            else h[i - r->n] = v;
        }
    }
    if (ok && (leggi_tok(f, b, sizeof b) || ferror(f))) ok = 0;
    fclose(f);
    if (!ok) muori("stato incompleto o incompatibile in '%s'. Scegli un altro --stato o usa --rinasci", percorso);
    return 1;
}

static void salva_stato(const char *percorso, const Rete *r, const double *s, const double *h)
{
    char tmp[4096];
    if (snprintf(tmp, sizeof tmp, "%s.XXXXXX", percorso) >= (int)sizeof tmp)
        muori("percorso dello stato troppo lungo");
    int fd = mkstemp(tmp);
    if (fd < 0) muori("non riesco a salvare lo stato in '%s': %s", percorso, strerror(errno));
    FILE *f = fdopen(fd, "w");
    if (!f) {
        close(fd);
        unlink(tmp);
        muori("non riesco a scrivere lo stato in '%s'", percorso);
    }
    if (h) fprintf(f, "ADAM0-STATO 2 %d %d\n", r->n, r->h);
    else fprintf(f, "ADAM0-STATO 1 %d\n", r->n);
    for (int i = 0; i < r->n; i++) fprintf(f, "%.17g # %s\n", s[i], r->nome[i]);
    if (h)
        for (int i = 0; i < r->h; i++) fprintf(f, "%.17g # H %s\n", h[i], r->hnome[i]);
    int errore = ferror(f);
    if (fclose(f) || errore || rename(tmp, percorso)) {
        int causa = errno;
        unlink(tmp);
        muori("salvataggio fallito in '%s': %s", percorso, strerror(causa));
    }
}

/* ------------------------------------------------------------------ l'interfaccia nel terminale
 *
 * Come la TUI di opencola. Dal basso verso l'alto:
 *
 *     barra di stato          l'ultima riga
 *     (riga vuota)
 *     > input                 quello che scrivi, anche su più righe
 *     (riga vuota)
 *     lettere in coda         il messaggio che entra, una lettera per giro
 *     frase in corso          quello che Adam0 sta dicendo
 *     conversazione           tutto il resto, sopra: scorre nel flusso normale del
 *                             terminale e resta nella sua cronologia
 *
 * Solo il pannello in basso viene ridisegnato, con spostamenti relativi del cursore:
 * niente regioni di scorrimento, niente righe assolute, nessuna riga piena fino all'ultima
 * colonna. È quello che funziona uguale in xterm, tmux, JetBrains e VS Code.
 */

typedef struct { const char *cuore_on, *cuore_off, *pieno, *vuoto, *punto; } Glifi;
static const Glifi UNICODE = {"♥", "♡", "█", "░", "·"};
static const Glifi ASCII = {"*", "o", "#", "-", "."};

#define STORICO 2000
typedef struct {
    int on;
    char riga[1024];             /* quello che stai scrivendo */
    size_t len;
    int esc;                     /* dentro una sequenza di escape della tastiera */
    char vivo[1024];             /* la frase che Adam0 sta dicendo */
    char coda[1024];             /* le lettere del messaggio che devono ancora entrare */
    char barra[2048];            /* la barra di stato, già colorata */
    int riga_cursore;            /* la riga del cursore dentro il pannello */
    int min_righe;               /* il pannello non si accorcia: resta in fondo */
    int H, W;
    char *storico[STORICO];      /* le ultime righe stampate, per ridisegnare dopo un resize */
    int nstorico;
    const Glifi *g;
    struct termios orig;
} Tui;

static Tui T;

static void dimensioni(int *W, int *H)
{
    struct winsize ws;
    *W = 80;
    *H = 24;
    if (ioctl(STDOUT_FILENO, TIOCGWINSZ, &ws) == 0 && ws.ws_col > 0 && ws.ws_row > 0) {
        *W = ws.ws_col;
        *H = ws.ws_row;
    }
}

/* Colonne occupate, saltando i colori. */
static int larghezza(const char *s)
{
    int w = 0;
    for (const unsigned char *p = (const unsigned char *)s; *p; p++) {
        if (*p == 0x1b) { while (*p && !isalpha(*p)) p++; if (!*p) break; continue; }
        if ((*p & 0xC0) != 0x80) w++;
    }
    return w;
}

/* Copia al massimo "colonne" caratteri visibili, tenendo i colori. */
static void tronca(char *out, size_t cap, const char *in, int colonne)
{
    size_t k = 0;
    int w = 0;
    for (const unsigned char *p = (const unsigned char *)in; *p && k + 8 < cap;) {
        if (*p == 0x1b) {
            while (*p && k + 8 < cap) {
                out[k++] = (char)*p;
                if (isalpha(*p++)) break;
            }
            continue;
        }
        if ((*p & 0xC0) != 0x80) {
            if (w >= colonne) break;
            w++;
        }
        out[k++] = (char)*p++;
    }
    out[k] = 0;
}

/* Le righe del pannello e la posizione del cursore (riga 0-based, colonna 1-based). */
typedef struct { char r[64][1024]; int n, cur_riga, cur_col; } Pannello;

static void aggiungi(Pannello *P, const char *testo)
{
    if (P->n < 64) tronca(P->r[P->n++], sizeof P->r[0], testo, T.W - 1);
}

static void componi(Pannello *P)
{
    char b[2048];
    P->n = 0;
    if (T.vivo[0]) aggiungi(P, T.vivo);
    aggiungi(P, "");
    /* l'input, a capo ogni W-3 colonne */
    int disp = T.W - 3 > 1 ? T.W - 3 : 1;
    const char *p = T.riga;
    int prima = 1, col = 3;
    do {
        char pezzo[1024];
        size_t k = 0;
        int w = 0;
        while (*p && w < disp && k + 4 < sizeof pezzo) {
            pezzo[k++] = *p++;
            while ((*p & 0xC0) == 0x80 && k + 1 < sizeof pezzo) pezzo[k++] = *p++;
            w++;
        }
        pezzo[k] = 0;
        snprintf(b, sizeof b, "%s%s", prima ? "> " : "  ", pezzo);
        P->cur_riga = P->n;
        col = 3 + w;
        aggiungi(P, b);
        prima = 0;
    } while (*p);
    if (col > T.W - 1) col = T.W - 1;
    P->cur_col = col;
    aggiungi(P, "");
    aggiungi(P, T.barra);
    /* troppo alto per il terminale: toglie righe in cima */
    int troppe = P->n - (T.H - 1);
    if (troppe > 0 && T.H > 1) {
        memmove(P->r, P->r + troppe, (size_t)(P->n - troppe) * sizeof P->r[0]);
        P->n -= troppe;
        P->cur_riga = P->cur_riga > troppe ? P->cur_riga - troppe : 0;
    }
}

static void scrivi_pannello(const Pannello *P)
{
    for (int i = 0; i < P->n; i++) {
        if (i) fputs("\r\n", stdout);
        fputs(P->r[i], stdout);
        fputs("\x1b[0m", stdout);
    }
    int su = P->n - 1 - P->cur_riga;
    if (su > 0) printf("\x1b[%dA", su);
    putchar('\r');
    if (P->cur_col > 1) printf("\x1b[%dC", P->cur_col - 1);
    fputs("\x1b[?25h\x1b[?2026l", stdout);
    T.riga_cursore = P->cur_riga;
    fflush(stdout);
}

/* Stampa "righe" sopra il pannello (possono essere NULL) e ridisegna il pannello. */
static void dipingi(const char *righe)
{
    static Pannello P;
    int W, H, nuove = 0;
    dimensioni(&W, &H);
    T.W = W;
    T.H = H;
    componi(&P);
    if (righe) for (const char *q = righe; *q; q++) nuove += *q == '\n';
    int min = T.min_righe - nuove;
    if (min < P.n) min = P.n;
    if (min > H) min = H;
    T.min_righe = min;
    int pad = min - P.n;
    if (pad > 0) {
        /* il riempimento va sotto la frase in corso, che resta attaccata alla conversazione */
        int da = T.vivo[0] ? 1 : 0;
        memmove(P.r + da + pad, P.r + da, (size_t)(P.n - da) * sizeof P.r[0]);
        for (int i = 0; i < pad; i++) P.r[da + i][0] = 0;
        P.n += pad;
        P.cur_riga += pad;
    }
    fputs("\x1b[?2026h\x1b[?25l\r", stdout);
    if (T.riga_cursore > 0) printf("\x1b[%dA", T.riga_cursore);
    fputs("\x1b[J", stdout);
    if (righe) {
        for (const char *q = righe; *q;) {
            const char *nl = strchr(q, '\n');
            size_t l = nl ? (size_t)(nl - q) : strlen(q);
            fwrite(q, 1, l, stdout);
            fputs("\x1b[0m\r\n", stdout);
            if (T.nstorico == STORICO) {
                free(T.storico[0]);
                memmove(T.storico, T.storico + 1, (STORICO - 1) * sizeof *T.storico);
                T.nstorico--;
            }
            T.storico[T.nstorico++] = strndup(q, l);
            q += l + (nl ? 1 : 0);
        }
    }
    scrivi_pannello(&P);
}

/* Ridisegna tutto lo schermo: le ultime righe della conversazione, poi il pannello. */
static void ridisegna_tutto(void)
{
    static Pannello P;
    dimensioni(&T.W, &T.H);
    componi(&P);
    int posto = T.H - P.n;
    int da = T.nstorico > posto ? T.nstorico - posto : 0;
    fputs("\x1b[?2026h\x1b[?25l\x1b[H\x1b[2J", stdout);
    for (int i = 0; i < posto - (T.nstorico - da); i++) fputs("\r\n", stdout);
    char b[4096];
    for (int i = da; i < T.nstorico; i++) {
        tronca(b, sizeof b, T.storico[i], T.W - 1);
        fputs(b, stdout);
        fputs("\x1b[0m\r\n", stdout);
    }
    T.min_righe = P.n;
    scrivi_pannello(&P);
}

static void tui_pannello(void)
{
    if (!T.on) return;
    int W, H;
    dimensioni(&W, &H);
    if (W != T.W || H != T.H) ridisegna_tutto();
    else dipingi(NULL);
}

/* La frase che la voce sta dicendo, e le righe di log arrivate nel frattempo: aspettano
 * la fine della frase, così non si infilano tra l'intestazione "voce" e il suo testo. */
static struct { char riga[512]; int attiva; } V;
static char rinviati[16384];

/* Una riga di conversazione: "ora corsia messaggio", a capo sotto il messaggio. */
static const char *colore_corsia(const char *c)
{
    if (!strcmp(c, "tu  ")) return "\x1b[1;97m";
    if (!strcmp(c, "voce")) return "\x1b[38;5;80m";
    if (!strcmp(c, "rete")) return "\x1b[38;5;75m";
    if (!strcmp(c, "wait")) return "\x1b[38;5;178m";
    return "\x1b[2m";
}

static void tui_evento(const char *corsia, const char *msg, const char *stile_msg)
{
    char ora[16], out[8192];
    time_t t = time(NULL);
    strftime(ora, sizeof ora, "%H:%M:%S", localtime(&t));
    int rientro = 14, larg = T.W - 1 - rientro;
    if (larg < 10) larg = 10;
    size_t k = 0;
    const char *p = msg;
    int prima = 1;
    do {
        if (prima)
            k += (size_t)snprintf(out + k, sizeof out - k, "\x1b[2m%s\x1b[0m %s%s\x1b[0m ", ora, colore_corsia(corsia), corsia);
        else
            k += (size_t)snprintf(out + k, sizeof out - k, "%*s", rientro, "");
        k += (size_t)snprintf(out + k, sizeof out - k, "%s", stile_msg);
        int w = 0;
        /* a capo sull'ultimo spazio che sta nella riga */
        const char *fine = p, *spazio = NULL;
        while (*fine && w < larg) {
            if (*fine == ' ') spazio = fine;
            fine++;
            while ((*fine & 0xC0) == 0x80) fine++;
            w++;
        }
        if (*fine && spazio && spazio > p) fine = spazio;
        while (p < fine && k + 4 < sizeof out) out[k++] = *p++;
        while (*p == ' ') p++;
        k += (size_t)snprintf(out + k, sizeof out - k, "\x1b[0m\n");
        prima = 0;
    } while (*p && k + 64 < sizeof out);
    out[k] = 0;
    if (V.attiva) {
        if (strlen(rinviati) + strlen(out) + 1 < sizeof rinviati) strcat(rinviati, out);
        tui_pannello();
        return;
    }
    dipingi(out);
}

/* La voce scorre come in opencola: una riga di log "ora voce" e sotto, a capo, il testo che
 * arriva lettera per lettera. Quando una riga è piena, o la frase finisce, resta nel flusso
 * così com'è stata scritta. */

static void voce_formatta(void)
{
    snprintf(T.vivo, sizeof T.vivo, "\x1b[36m%s\x1b[0m", V.riga);
}

static void voce_lettera(char c)
{
    if (!V.attiva) {
        char ora[16], intest[128];
        time_t t = time(NULL);
        strftime(ora, sizeof ora, "%H:%M:%S", localtime(&t));
        snprintf(intest, sizeof intest, "\x1b[2m%s\x1b[0m %svoce\x1b[0m\n", ora, colore_corsia("voce"));
        V.riga[0] = 0;
        V.attiva = 1;
        dipingi(intest);
    }
    size_t l = strlen(V.riga);
    if (c == ' ' && l == 0) return; /* una riga nuova non comincia con uno spazio */
    if (l + 1 < sizeof V.riga) {
        V.riga[l] = c;
        V.riga[l + 1] = 0;
    }
    int W, H;
    dimensioni(&W, &H);
    if ((int)strlen(V.riga) > W - 1) {
        /* riga piena: resta com'è fino all'ultimo spazio, il resto continua sotto */
        char *sp = strrchr(V.riga, ' ');
        char resto[512] = "";
        if (sp && sp != V.riga) {
            snprintf(resto, sizeof resto, "%s", sp + 1);
            *sp = 0;
        } else {
            snprintf(resto, sizeof resto, "%s", V.riga + strlen(V.riga) - 1);
            V.riga[strlen(V.riga) - 1] = 0;
        }
        voce_formatta();
        char riga[2048];
        snprintf(riga, sizeof riga, "%s\n", T.vivo);
        T.vivo[0] = 0;
        dipingi(riga);
        snprintf(V.riga, sizeof V.riga, "%s", resto);
    }
    voce_formatta();
}

static void voce_fine(void)
{
    if (!V.attiva) return;
    voce_formatta();
    static char riga[20480];
    snprintf(riga, sizeof riga, "%s\n", T.vivo);
    T.vivo[0] = 0;
    V.attiva = 0;
    if (strlen(riga) + strlen(rinviati) + 1 < sizeof riga) strcat(riga, rinviati);
    rinviati[0] = 0;
    dipingi(riga);
}

static void tui_avvia(int ascii)
{
    const char *te = getenv("TERMINAL_EMULATOR");
    T.g = ascii || (te && strstr(te, "JetBrains")) ? &ASCII : &UNICODE;
    tcgetattr(STDIN_FILENO, &T.orig);
    struct termios t = T.orig;
    t.c_lflag &= ~(ICANON | ECHO);
    t.c_cc[VMIN] = 0;
    t.c_cc[VTIME] = 0;
    tcsetattr(STDIN_FILENO, TCSANOW, &t);
    T.on = 1;
    ridisegna_tutto();
}

static void tui_chiudi(void)
{
    if (!T.on) return;
    T.on = 0;
    /* toglie il pannello: la conversazione resta sopra, nella cronologia */
    fputs("\x1b[0m\r", stdout);
    if (T.riga_cursore > 0) printf("\x1b[%dA", T.riga_cursore);
    fputs("\x1b[J\x1b[?25h\x1b[?2026l", stdout);
    fflush(stdout);
    tcsetattr(STDIN_FILENO, TCSANOW, &T.orig);
}

static void barretta(char *out, size_t cap, double v, int larg)
{
    if (v < 0) v = 0;
    if (v > 1) v = 1;
    int pieni = (int)lround(v * larg);
    size_t k = 0;
    out[0] = 0;
    for (int i = 0; i < larg && k + 4 < cap; i++)
        k += (size_t)snprintf(out + k, cap - k, "%s", i < pieni ? T.g->pieno : T.g->vuoto);
}

/* La barra di stato come in opencola: logo, parte viva, il resto; larga W-1 colonne. */
static void componi_barra(const char *vivo, const char *resto)
{
    int W, H;
    dimensioni(&W, &H);
    int larg = W - 1;
    char logo[64], v[512], r[1024];
    snprintf(logo, sizeof logo, " Adam0 ");
    tronca(v, sizeof v, vivo, larg - larghezza(logo));
    tronca(r, sizeof r, resto, larg - larghezza(logo) - larghezza(v));
    int pad = larg - larghezza(logo) - larghezza(v) - larghezza(r);
    snprintf(T.barra, sizeof T.barra,
             "\x1b[1;97m\x1b[48;2;92;46;168m%s\x1b[0m\x1b[48;2;30;90;60m\x1b[97m%s\x1b[0m"
             "\x1b[48;2;45;55;65m\x1b[38;2;190;200;210m%s%*s\x1b[0m",
             logo, v, r, pad > 0 ? pad : 0, "");
}

/* ------------------------------------------------------------------ il corpo
 *
 * Il carico della macchina su cui Adam0 gira, come ingressi continui CPU, RAM, GPU (0..1).
 * Leggerlo non deve pesare: si campiona una volta ogni "periodo" secondi (1 s), leggendo
 * pochi byte da file del kernel, e a ogni giro si riscrive l'ultimo valore letto.
 *   CPU  1 − Δinattivo/Δtotale da /proc/stat
 *   RAM  1 − MemAvailable/MemTotal da /proc/meminfo
 *   GPU  AMD: gpu_busy_percent; Intel i915: 1 − Δrc6_residency/Δt; Intel xe: idle_residency.
 *        NVIDIA non espone il carico senza lanciare programmi esterni: lì GPU resta assente.
 */
typedef struct {
    int iCPU, iRAM, iGPU;
    double cpu, ram, gpu;
    int cpu_valida, ram_valida;
    int gpu_tipo;                  /* 0 assente, 1 percentuale, 2 tempo d'inattività in ms */
    char gpu_file[512];
    unsigned long long tot, idle;  /* ultimo campione della CPU */
    double gpu_idle_ms, gpu_t;     /* ultimo campione della GPU */
    double periodo, prossimo;
    int finto;                     /* valori imposti con /corpo */
} Corpo;

static Corpo CORPO;

static int leggi_file(const char *percorso, char *buf, size_t cap)
{
    int fd = open(percorso, O_RDONLY);
    if (fd < 0) return 0;
    ssize_t k = read(fd, buf, cap - 1);
    close(fd);
    if (k <= 0) return 0;
    buf[k] = 0;
    return 1;
}

static void corpo_avvia(Corpo *c, double periodo)
{
    glob_t g;
    c->periodo = periodo;
    c->gpu_tipo = 0;
    const char *modelli[][2] = {
        {"/sys/class/drm/card*/device/gpu_busy_percent", "1"},
        {"/sys/class/drm/card*/gt/gt0/rc6_residency_ms", "2"},
        {"/sys/class/drm/card*/device/tile0/gt0/gtidle/idle_residency_ms", "2"}};
    for (size_t k = 0; k < 3 && !c->gpu_tipo; k++)
        if (glob(modelli[k][0], 0, NULL, &g) == 0) {
            if (g.gl_pathc > 0) {
                snprintf(c->gpu_file, sizeof c->gpu_file, "%s", g.gl_pathv[0]);
                c->gpu_tipo = modelli[k][1][0] - '0';
            }
            globfree(&g);
        }
}

static void corpo_leggi(Corpo *c, double ora)
{
    char b[4096];
    c->cpu_valida = c->ram_valida = 0;
    if (leggi_file("/proc/stat", b, sizeof b)) {
        unsigned long long v[10] = {0}, tot = 0;
        sscanf(b, "cpu %llu %llu %llu %llu %llu %llu %llu %llu", &v[0], &v[1], &v[2], &v[3], &v[4], &v[5], &v[6], &v[7]);
        for (int i = 0; i < 8; i++) tot += v[i];
        unsigned long long idle = v[3] + v[4];
        if (c->tot && tot > c->tot) {
            c->cpu = 1.0 - (double)(idle - c->idle) / (double)(tot - c->tot);
            c->cpu_valida = 1;
        }
        c->tot = tot;
        c->idle = idle;
    }
    if (leggi_file("/proc/meminfo", b, sizeof b)) {
        char *t = strstr(b, "MemTotal:"), *a = strstr(b, "MemAvailable:");
        double tot = t ? atof(t + 9) : 0, disp = a ? atof(a + 13) : 0;
        if (tot > 0 && a) {
            c->ram = 1.0 - disp / tot;
            c->ram_valida = 1;
        }
    }
    if (c->gpu_tipo && leggi_file(c->gpu_file, b, sizeof b)) {
        double x = atof(b);
        if (c->gpu_tipo == 1) c->gpu = x / 100.0;
        else {
            if (c->gpu_t > 0 && ora > c->gpu_t) c->gpu = 1.0 - (x - c->gpu_idle_ms) / ((ora - c->gpu_t) * 1000.0);
            c->gpu_idle_ms = x;
            c->gpu_t = ora;
        }
    }
    c->cpu = c->cpu < 0 ? 0 : c->cpu > 1 ? 1 : c->cpu;
    c->gpu = c->gpu < 0 ? 0 : c->gpu > 1 ? 1 : c->gpu;
}

/* ------------------------------------------------------------------ il mondo */

#define CODA 8192
typedef struct {
    double senso;      /* valore che il mondo riscrive in SENSO a ogni giro */
    int attesa;        /* c'è un evento che aspetta la porta aperta */
    double evento;
    int avvisato, avvisato_testo;
    int stampa_stato;
    int coda[CODA];    /* lettere del messaggio, come indici dei neuroni CAR_x */
    int testa, fondo;
    int racconto;      /* racconta le regole che si accendono */
} Mondo;

static volatile sig_atomic_t fermati = 0;
static void al_segnale(int sig) { (void)sig; fermati = 1; }

static double t_sim = 0;
static int traccia = 0;

/* Ogni riga che non è la barra passa da qui. stile: 0 racconto, 1 tu, 2 adam0, 3 sistema */
static void scrivi(int stile, const char *testo)
{
    if (T.on) {
        switch (stile) {
        case 0: tui_evento("rete", testo, "\x1b[2m"); break;
        case 1: tui_evento("tu  ", testo, "\x1b[1;97m"); break;
        case 2: tui_evento("voce", testo, "\x1b[36m"); break;
        case 4: tui_evento("wait", testo, ""); break;
        default: tui_evento("info", testo, "");
        }
    } else {
        const char *pre = stile == 2 ? "adam0> " : stile == 1 ? "tu> " : "";
        printf(traccia ? "# [%8.2f s] %s%s\n" : "[%8.2f s] %s%s\n", t_sim, pre, testo);
        fflush(stdout);
    }
}

static void racconta(int stile, const char *fmt, ...)
{
    char b[1024];
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(b, sizeof b, fmt, ap);
    va_end(ap);
    scrivi(stile, b);
}

static double taglia01(double x) { return x < 0 ? 0 : x > 1 ? 1 : x; }

/* Il contratto del testo: quali neuroni sono l'orecchio e quali la voce. */
typedef struct {
    int iFT, iSPAZIO, iINVIO, iPARLA, iPARLANDO;
    int car[256];          /* lettera ascii -> neurone CAR_x */
    int nvoce, voce_i[128];
    char voce_c[128];
} Testo;

static Testo X;

static void prepara_testo(const Rete *r)
{
    static const struct { const char *nome; char c; } SPECIALI[] = {
        {"spazio", ' '}, {"punto", '.'}, {"virgola", ','}, {"esclamativo", '!'},
        {"domanda", '?'}, {"duepunti", ':'}, {"apostrofo", '\''}};
    for (int k = 0; k < 256; k++) X.car[k] = -1;
    X.iFT = trova(r, "FT", R_DEM, 0);
    X.iSPAZIO = trova(r, "CAR_spazio", R_DEM, 0);
    X.iINVIO = trova(r, "CAR_invio", R_DEM, 0);
    X.iPARLA = trova(r, "PARLA", R_OUT, 0);
    X.iPARLANDO = trova(r, "PARLANDO", R_OUT, 0);
    for (int i = 0; i < r->n; i++) {
        const char *nm = r->nome[i];
        if (!strncmp(nm, "CAR_", 4) && strlen(nm) == 5) X.car[(unsigned char)nm[4]] = i;
        if (!strncmp(nm, "VOCE_", 5) && X.nvoce < 128) {
            const char *suf = nm + 5;
            char c = 0;
            if (strlen(suf) == 1) c = suf[0];
            for (size_t k = 0; k < sizeof SPECIALI / sizeof *SPECIALI; k++)
                if (!strcmp(suf, SPECIALI[k].nome)) c = SPECIALI[k].c;
            if (c) {
                X.voce_i[X.nvoce] = i;
                X.voce_c[X.nvoce++] = c;
            }
        }
    }
}

static int ha_orecchio(void) { return X.iFT >= 0 && X.iSPAZIO >= 0 && X.iINVIO >= 0; }

static void accoda(Mondo *m, int neurone)
{
    if ((m->fondo + 1) % CODA == m->testa) return; /* coda piena: la lettera si perde */
    m->coda[m->fondo] = neurone;
    m->fondo = (m->fondo + 1) % CODA;
}

static int in_coda(const Mondo *m) { return (m->fondo - m->testa + CODA) % CODA; }

/* Normalizza il messaggio: minuscole, vocali accentate senza accento, il resto è spazio. */
static void messaggio(Mondo *m, const char *testo)
{
    if (!ha_orecchio()) {
        racconta(3, "questa rete non ha l'orecchio: niente neuroni FT e CAR_x");
        return;
    }
    int spazio = 1;
    for (const unsigned char *p = (const unsigned char *)testo; *p; p++) {
        int c = tolower(*p);
        if (*p == 0xC3 && p[1]) {
            unsigned char d = p[1] | 0x20;
            c = d >= 0xA0 && d <= 0xA5 ? 'a' : d >= 0xA8 && d <= 0xAB ? 'e' : d >= 0xAC && d <= 0xAF ? 'i'
              : d >= 0xB2 && d <= 0xB6 ? 'o' : d >= 0xB9 && d <= 0xBC ? 'u' : ' ';
            p++;
        } else if (*p >= 0x80) {
            c = ' ';
        }
        int n = c < 256 ? X.car[c] : -1;
        if (n < 0 || c == ' ') {
            if (!spazio) accoda(m, X.iSPAZIO);
            spazio = 1;
        } else {
            accoda(m, n);
            spazio = 0;
        }
    }
    if (!spazio) accoda(m, X.iSPAZIO);
    accoda(m, X.iINVIO);
    m->avvisato_testo = 0;
}

static void comando(Mondo *m, char *riga)
{
    while (isspace((unsigned char)*riga)) riga++;
    char *e = riga + strlen(riga);
    while (e > riga && isspace((unsigned char)e[-1])) *--e = 0;
    if (!*riga) return;
    if (*riga != '/') {
        if (!T.on) racconta(1, "%s", riga);
        messaggio(m, riga);
        return;
    }
    riga++;
    char parola[32] = "";
    double x = NAN;
    int k = sscanf(riga, "%31s %lf", parola, &x);
    if (k == 2 && !isfinite(x)) { racconta(3, "il valore deve essere finito"); return; }
    if (!strcmp(parola, "evento") || !strcmp(parola, "e")) {
        double v = k == 2 ? taglia01(x) : 1.0;
        if (v <= 0) { racconta(3, "un evento d'intensità 0 non è un evento"); return; }
        if (m->attesa) racconta(3, "porta: l'evento %.2f sostituisce quello in attesa", m->evento);
        m->attesa = 1;
        m->evento = v;
        m->avvisato = 0;
    } else if (!strcmp(parola, "senso") || !strcmp(parola, "s")) {
        if (k != 2) { racconta(3, "uso: /senso <0..1>"); return; }
        m->senso = taglia01(x);
        racconta(3, "mondo: SENSO = %.2f, riscritto a ogni giro", m->senso);
    } else if (!strcmp(parola, "corpo")) {
        double c = NAN, r = NAN, g = NAN;
        int n = sscanf(riga, "%*s %lf %lf %lf", &c, &r, &g);
        if ((n >= 2 && !isfinite(r)) || (n >= 3 && !isfinite(g))) {
            racconta(3, "i carichi devono essere finiti");
            return;
        }
        if (strstr(riga, "vero")) {
            CORPO.finto = 0;
            CORPO.prossimo = 0;
            racconta(3, "corpo: torna a sentire la macchina vera");
        } else if (n >= 1) {
            CORPO.finto = 1;
            CORPO.cpu = taglia01(c);
            if (n >= 2) CORPO.ram = taglia01(r);
            if (n >= 3) CORPO.gpu = taglia01(g);
            racconta(3, "corpo imposto: cpu %.2f · ram %.2f · gpu %.2f (/corpo vero per tornare alla macchina)",
                     CORPO.cpu, CORPO.ram, CORPO.gpu);
        } else {
            char g[32];
            if (CORPO.gpu_tipo || CORPO.finto) snprintf(g, sizeof g, "%.2f", CORPO.gpu);
            else snprintf(g, sizeof g, "assente");
            racconta(3, "corpo: cpu %.2f · ram %.2f · gpu %s%s · campionato ogni %.1f s%s", CORPO.cpu, CORPO.ram, g,
                     CORPO.finto ? " (imposto)" : "", CORPO.periodo, CORPO.gpu_tipo ? "" : " · gpu: nessun contatore leggibile");
        }
    } else if (IO.presente && !strcmp(parola, "ritorno")) {
        char modo[32] = "";
        sscanf(riga, "%*s %31s", modo);
        if (!strcmp(modo, "diretto")) IO.filo = 0;
        else if (!strcmp(modo, "muto")) IO.filo = 1;
        else if (!strcmp(modo, "invertito")) IO.filo = 2;
        else if (!strcmp(modo, "replica")) { IO.filo = 3; IO.aggancia = 1; }
        else { racconta(3, "uso: /ritorno diretto|muto|invertito|replica"); return; }
        racconta(3, "filo di ritorno %s", modo);
    } else if (IO.presente && !strcmp(parola, "innesto")) {
        char modo[32] = "";
        sscanf(riga, "%*s %31s", modo);
        if (!IO.circuito) { racconta(3, "nessun circuito caricato"); return; }
        if (!strcmp(modo, "on")) IO.attivo = 1;
        else if (!strcmp(modo, "off")) IO.attivo = 0;
        else { racconta(3, "uso: /innesto on|off"); return; }
        racconta(3, "innesto %s", IO.attivo ? "collegato" : "scollegato");
    } else if (!strcmp(parola, "stato")) {
        m->stampa_stato = 1;
    } else if (!strcmp(parola, "racconto")) {
        m->racconto = !m->racconto;
        racconta(3, "racconto delle regole %s", m->racconto ? "acceso" : "spento");
    } else if (!strcmp(parola, "dormi") || !strcmp(parola, "esci")) {
        fermati = 1;
    } else if (!strcmp(parola, "aiuto") || !strcmp(parola, "?")) {
        racconta(3, "scrivi una frase e premi invio: entra una lettera per giro, se l'attenzione è aperta");
        if (IO.presente) {
            racconta(3, "chi sei? · mi chiamo ... · come mi chiamo? · dimentica il mio nome · sei cosciente?");
            racconta(3, "verifica il segnale · e ora? · sensori · ricorda il carico · com'era la cpu?");
            racconta(3, "qual e' il tuo pid? · il primo pid? · sei lo stesso processo? · ripeti");
            racconta(3, "fai una prova · che cosa hai scoperto? · /ritorno diretto|muto|invertito|replica · /innesto on|off");
        } else racconta(3, "parole che conosce: ciao · chi sei · come stai · grazie · zitto · macchina");
        racconta(3, "comandi: /evento [0..1] · /senso <0..1> · /corpo [cpu ram gpu | vero] · /stato · /racconto · /dormi");
    } else {
        racconta(3, "comando sconosciuto: /%s (scrivi /aiuto)", riga);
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

/* La tastiera dell'interfaccia: un tasto alla volta. */
static void leggi_tasti(Mondo *m)
{
    unsigned char b[256];
    ssize_t k;
    while ((k = read(STDIN_FILENO, b, sizeof b)) > 0) {
        for (ssize_t i = 0; i < k; i++) {
            unsigned char c = b[i];
            if (T.esc) {
                if (T.esc == 1 && c != '[' && c != 'O') T.esc = 0;
                else if (T.esc == 1) T.esc = 2;
                else if (c >= 0x40 && c <= 0x7E) T.esc = 0;
                continue;
            }
            if (c == 0x1b) T.esc = 1;
            else if (c == '\r' || c == '\n') {
                char riga[1024];
                snprintf(riga, sizeof riga, "%s", T.riga);
                T.riga[0] = 0;
                T.len = 0;
                if (riga[0] && riga[0] != '/') scrivi(1, riga);
                else if (riga[0]) scrivi(3, riga);
                comando(m, riga);
            } else if (c == 0x7f || c == 0x08) {
                while (T.len > 0 && ((unsigned char)T.riga[T.len - 1] & 0xC0) == 0x80) T.len--;
                if (T.len > 0) T.len--;
                T.riga[T.len] = 0;
            } else if (c == 0x04) {
                fermati = 1;
            } else if (c == 0x15) {
                T.len = 0;
                T.riga[0] = 0;
            } else if (c >= 0x20 && T.len + 1 < sizeof T.riga) {
                T.riga[T.len++] = (char)c;
                T.riga[T.len] = 0;
            }
        }
        tui_pannello();
    }
}

typedef struct { long giro; char testo[256]; } Battuta;

static Battuta *leggi_copione(const char *percorso, int *quante)
{
    FILE *f = fopen(percorso, "r");
    if (!f) muori("non riesco ad aprire il copione '%s'", percorso);
    Battuta *v = NULL;
    int n = 0, cap = 0;
    char riga[512];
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
         "  --sincrono         due tick per giro, aggiorna S e H insieme (automatico con adam0-io)\n"
         "  --innesto FILE     cache del circuito facoltativo per adam0-io\n"
         "  --semplice         niente interfaccia: righe di testo (automatico se non è un terminale)\n"
         "  --ascii            interfaccia con soli caratteri ASCII (automatico nei terminali JetBrains)\n"
         "  --stampa X         in modalità semplice, righe di stato al secondo (predefinito 0)\n"
         "  --sensi X          campiona CPU, RAM e GPU ogni X secondi (predefinito 1; 0 = mai)\n"
         "  --porta FIFO       accetta messaggi e comandi anche da una FIFO (la crea se manca)\n"
         "  --uscite FILE      riscrive le uscite continue in un file, due volte al secondo\n"
         "  --copione FILE     righe da eseguire a giri stabiliti: \"<giro> <messaggio o /comando>\"\n"
         "  --dt-simulato X    non usa l'orologio: ogni giro dura X secondi, senza attese\n"
         "  --giri N           si addormenta dopo N giri\n"
         "  --traccia          stampa S prima e T dopo il giro, anche I al primo tick sincrono\n"
         "\n"
         "scrivi una frase per parlargli; le righe che iniziano con / sono comandi:\n"
         "  /evento [x]  un evento d'intensità x in (0,1]: entra se l'ATTENZIONE è aperta\n"
         "  /senso x     il valore che il mondo riscrive a ogni giro in SENSO\n"
         "  /corpo c r g impone CPU, RAM, GPU (0..1); /corpo vero torna alla macchina\n"
         "  /ritorno diretto|muto|invertito|replica   collega la sonda di adam0-io\n"
         "  /innesto on|off                    abilita o scollega il circuito caricato\n"
         "  /stato       stampa i neuroni del nucleo\n"
         "  /racconto    accende o spegne il racconto delle regole\n"
         "  /dormi       salva la memoria ed esce (anche Ctrl-C o Ctrl-D)");
}

/* I neuroni "del nucleo" sono quelli con un nome senza '_': il resto sono registri. */
static int del_nucleo(const Rete *r, int i) { return strchr(r->nome[i], '_') == NULL; }

static void stampa_traccia(const Rete *r, char tipo, long giro, const double *s)
{
    printf("%c %ld %.6f", tipo, giro, t_sim);
    for (int i = 0; i < r->n; i++)
        if (del_nucleo(r, i)) printf(" %.17g", s[i]);
    putchar('\n');
}

static double val(const double *s, int i) { return i >= 0 ? s[i] : 0; }

static void scrivi_corpo(double *s, int ripreso, int simulato)
{
    if (CORPO.iCPU >= 0) s[CORPO.iCPU] = CORPO.cpu;
    if (CORPO.iRAM >= 0) s[CORPO.iRAM] = CORPO.ram;
    if (CORPO.iGPU >= 0) s[CORPO.iGPU] = CORPO.gpu;
    if (!IO.presente) return;
    for (int i = 0; i < IO.n_pid; i++) s[IO.pid[i]] = 1;
    s[IO.ripreso] = ripreso;
    s[IO.simulato] = CORPO.finto || simulato;
    s[IO.sensori] = CORPO.finto || simulato || (CORPO.cpu_valida && CORPO.ram_valida);
    s[IO.innesto] = IO.attivo;
    s[IO.ritorno] = IO.filo == 1 ? 0 : IO.filo == 2 ? 1 - s[IO.sonda] :
                    IO.filo == 3 ? IO.replica : s[IO.sonda];
}

int main(int argc, char **argv)
{
    const char *f_pesi = "pesi/adam0.pesi", *f_stato = NULL, *f_porta = NULL, *f_innesto = NULL;
    const char *f_uscite = NULL, *f_copione = NULL;
    double hz = 20, stampa = 0, dt_sim = 0, sensi = 1.0;
    long giri_max = -1;
    int rinasci = 0, semplice = 0, ascii = 0, sincrono = 0;

    for (int i = 1; i < argc; i++) {
        const char *a = argv[i];
#define VAL() (i + 1 < argc ? argv[++i] : (muori("%s vuole un valore", a), ""))
        if (!strcmp(a, "--pesi")) f_pesi = VAL();
        else if (!strcmp(a, "--stato")) f_stato = VAL();
        else if (!strcmp(a, "--rinasci")) rinasci = 1;
        else if (!strcmp(a, "--sincrono")) sincrono = 1;
        else if (!strcmp(a, "--innesto")) f_innesto = VAL();
        else if (!strcmp(a, "--hz")) hz = atof(VAL());
        else if (!strcmp(a, "--semplice")) semplice = 1;
        else if (!strcmp(a, "--ascii")) ascii = 1;
        else if (!strcmp(a, "--sensi")) sensi = atof(VAL());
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
    if (!isfinite(hz) || hz <= 0) muori("--hz deve essere positivo e finito");
    if (!isfinite(dt_sim) || !isfinite(sensi) || !isfinite(stampa)) muori("servono tempi finiti");

    Rete r;
    carica_pesi(f_pesi, &r);
    prepara_profilo(&r, f_innesto);
    if (IO.presente) sincrono = 1;
    if (!f_stato) {
        if (IO.presente) f_stato = IO.circuito ? "stato/io-qwen.stato" : "stato/io.stato";
        else f_stato = sincrono ? "stato/sincrono.stato" : "stato/adam0.stato";
    }
    const int iDT = trova(&r, "DT", R_CONT, 1), iSENSO = trova(&r, "SENSO", R_CONT, 1);
    const int iF = trova(&r, "F", R_DEM, 1), iEV = trova(&r, "EVENTO", R_DEM, 1);
    const int iATT = trova(&r, "ATTENZIONE", R_OUT, 1);
    prepara_testo(&r);
    CORPO.iCPU = trova(&r, "CPU", R_CONT, 0);
    CORPO.iRAM = trova(&r, "RAM", R_CONT, 0);
    CORPO.iGPU = trova(&r, "GPU", R_CONT, 0);
    corpo_avvia(&CORPO, sensi);
    const int iINT = cerca(&r, "INTENZIONE"), iABI = cerca(&r, "ABITUAZIONE"), iQUI = cerca(&r, "QUIETE");
    const int iUMO = cerca(&r, "UMORE"), iBAT = cerca(&r, "BATTITO");

    double *s = alloca_zero(r.n, sizeof *s), *s2 = alloca_zero(r.n, sizeof *s2);
    double *h = alloca_zero(r.h, sizeof *h), *hprec = alloca_zero(r.h, sizeof *hprec);
    double *h2 = sincrono ? alloca_zero(r.h, sizeof *h2) : NULL;

    int usa_tui = !semplice && !traccia && dt_sim <= 0 && isatty(STDIN_FILENO) && isatty(STDOUT_FILENO);
    if (usa_tui) tui_avvia(ascii);

    /* Configurazione d'anello: le percentuali della teoria. */
    int conta[N_RUOLI] = {0};
    for (int i = 0; i < r.n; i++) conta[r.ruolo[i]]++;
    double n = r.n;
    racconta(3, "Adam0 · rete chiusa %d-%d-%d · ingressi continui %.1f%% · a richiesta %.1f%% · "
                "memoria tra i giri %.1f%% · tra gli eventi %.1f%% · uscite continue %.1f%%",
             r.n, r.h, r.n, 100 * conta[R_CONT] / n, 100 * conta[R_DEM] / n, 100 * (1 - conta[R_CONT] / n),
             100 * (1 - (conta[R_CONT] + conta[R_DEM]) / n), 100 * conta[R_OUT] / n);
    if (traccia) {
        printf("# nomi");
        for (int i = 0; i < r.n; i++)
            if (del_nucleo(&r, i)) printf(" %s", r.nome[i]);
        putchar('\n');
    }

    if (sincrono) racconta(3, "clock sincrono · due tick per giro · stato persistente S e H");
    if (IO.presente) racconta(3, "esperimento 10 · innesto %s · prova «chi sei?» o /aiuto",
                             IO.attivo ? "collegato" : "assente");
    int ok = rinasci ? 0 : carica_stato(f_stato, &r, s, sincrono ? h : NULL);
    if (ok == 1) {
        racconta(3, "si risveglia: la memoria di prima è in %s", f_stato);
    } else {
        memcpy(s, r.nascita, r.n * sizeof *s);
        if (sincrono) {
            /* Seconda traiettoria priva di eventi, nata senza contributo del donatore. */
            int attivo = IO.attivo;
            IO.attivo = 0;
            if (IO.presente) s[IO.cpu] = s[IO.ram] = 0.5;
            attiva(&r, s, h);
            IO.attivo = attivo;
        }
        racconta(3, "nasce: stato iniziale dal file dei pesi");
    }

    Mondo m = {0};
    m.racconto = 1;
    Porta tastiera = {STDIN_FILENO, "", 0, !usa_tui}, porta = {-1, "", 0, 0};
    fcntl(STDIN_FILENO, F_SETFL, fcntl(STDIN_FILENO, F_GETFL) | O_NONBLOCK);
    if (f_porta) {
        if (mkfifo(f_porta, 0600) && errno != EEXIST) muori("mkfifo %s: %s", f_porta, strerror(errno));
        porta.fd = open(f_porta, O_RDWR | O_NONBLOCK); /* RDWR: la FIFO non va mai in EOF */
        if (porta.fd < 0) muori("non riesco ad aprire la porta %s: %s", f_porta, strerror(errno));
        porta.vivo = 1;
        racconta(3, "porta aperta: echo \"ciao\" > %s", f_porta);
    }
    int nb = 0;
    Battuta *copione = f_copione ? leggi_copione(f_copione, &nb) : NULL;

    struct sigaction sa = {0};
    sa.sa_handler = al_segnale;
    sigaction(SIGINT, &sa, NULL);
    sigaction(SIGTERM, &sa, NULL);

    const double periodo = 1.0 / hz;
    double t_prec = adesso(), scadenza = t_prec + periodo, t_stampa = 0, t_ult = 0, dt_medio = periodo;
    double t_uscite = 0;
    long giro = 0, g_ult = 0;
    char frase[1024] = "";
    size_t lfrase = 0;
    int parlava = 0;
    if (usa_tui) racconta(3, "vive a %.0f giri/s. Scrivi una frase e premi invio; /aiuto per i comandi, Ctrl-C per farlo dormire.", hz);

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
        dt_medio += 0.05 * (dt - dt_medio);

        /* 2. quello che arriva dal mondo */
        if (usa_tui) leggi_tasti(&m);
        leggi_porta(&tastiera, &m);
        leggi_porta(&porta, &m);
        for (int b = 0; b < nb; b++)
            if (copione[b].giro == giro) comando(&m, copione[b].testo);

        /* 3. ingressi continui */
        s[iDT] = dt;
        s[iSENSO] = m.senso;
        /* il corpo: in tempo simulato resta a 0 (o a quanto imposto), così le prove sono ripetibili */
        if (dt_sim <= 0 && !CORPO.finto && CORPO.periodo > 0) {
            double ora = adesso();
            if (ora >= CORPO.prossimo) {
                corpo_leggi(&CORPO, ora);
                CORPO.prossimo = ora + CORPO.periodo;
            }
        }
        /* Il simulatore della replica copia un solo bit per partire in fase.
         * Da qui in avanti alterna da solo, sul medesimo clock globale. */
        if (IO.aggancia) {
            IO.replica = s[IO.sonda] > 0.5;
            IO.aggancia = 0;
        }
        scrivi_corpo(s, ok == 1, dt_sim > 0);

        /* 4. ingressi a richiesta, attraverso la maschera dell'attenzione */
        int aperta = s[iATT] >= 0.5;
        if (m.attesa) {
            if (aperta) {
                s[iF] = 1.0;
                s[iEV] = m.evento;
                m.attesa = 0;
                if (m.racconto) racconta(0, "porta: entra l'evento %.2f", m.evento);
            } else if (!m.avvisato) {
                m.avvisato = 1;
                racconta(4, "porta: l'evento %.2f aspetta, l'attenzione è chiusa", m.evento);
            }
        }
        if (in_coda(&m)) {
            if (aperta && (!IO.presente || s[IO.turno] < .5)) {
                s[X.iFT] = 1.0;
                s[m.coda[m.testa]] = 1.0;
                m.testa = (m.testa + 1) % CODA;
            } else if (!aperta && !m.avvisato_testo) {
                m.avvisato_testo = 1;
                racconta(4, "il messaggio aspetta: l'attenzione è chiusa");
            }
        }
        if (traccia) stampa_traccia(&r, 'S', giro, s);

        /* 5. un giro dell'anello */
        const double *regole = sincrono ? h2 : h;
        memcpy(hprec, regole, r.h * sizeof *hprec);
        if (sincrono) {
            tick(&r, s, h, s2, h2);
            if (traccia) stampa_traccia(&r, 'I', giro, s2);
            /* Il taglio dispari riceve gli stessi sensi, senza lettere né eventi.
             * La voce e il racconto osservano la sola traiettoria pari. */
            s2[iDT] = dt;
            s2[iSENSO] = m.senso;
            scrivi_corpo(s2, ok == 1, dt_sim > 0);
            tick(&r, s2, h2, s, h);
        } else {
            attiva(&r, s, h);
            ritorna(&r, h, s2);
            memcpy(s, s2, r.n * sizeof *s);
        }

        if (IO.filo == 3) IO.replica = !IO.replica;

        /* 6. racconto delle regole */
        for (int j = 0; j < r.h && m.racconto; j++) {
            if (!r.narra[j]) continue;
            char lab[48];
            snprintf(lab, sizeof lab, "%s", r.hnome[j]);
            for (char *c = lab; *c; c++) if (*c == '_') *c = ' ';
            if (regole[j] > 0 && hprec[j] <= 0) racconta(0, "%s", lab);
            else if (r.narra[j] == 2 && regole[j] <= 0 && hprec[j] > 0) racconta(0, "fine: %s", lab);
        }

        /* 7. la voce: uscite continue lette come testo */
        if (X.iPARLA >= 0 && s[X.iPARLA] > 0.5 && X.nvoce) {
            int best = 0;
            for (int k = 1; k < X.nvoce; k++)
                if (s[X.voce_i[k]] > s[X.voce_i[best]]) best = k;
            if (lfrase + 1 < sizeof frase) {
                frase[lfrase++] = X.voce_c[best];
                frase[lfrase] = 0;
            }
            if (T.on) voce_lettera(X.voce_c[best]);
        }
        int parla = X.iPARLANDO >= 0 && s[X.iPARLANDO] > 0.5;
        if (parlava && !parla && lfrase) {
            if (T.on) voce_fine();
            else scrivi(2, frase);
            lfrase = 0;
            frase[0] = 0;
        }
        parlava = parla;

        /* 8. uscite continue: traccia, barra di stato, righe, file */
        if (traccia) stampa_traccia(&r, 'T', giro, s);
        if (T.on) {
            /* le lettere del messaggio che devono ancora entrare: nella barra, che non si muove */
            size_t k = 0;
            for (int q = m.testa; q != m.fondo && k + 2 < sizeof T.coda; q = (q + 1) % CODA) {
                int nr = m.coda[q];
                char ch = nr == X.iSPAZIO ? ' ' : nr == X.iINVIO ? 0 : r.nome[nr][4];
                if (ch) T.coda[k++] = ch;
            }
            T.coda[k] = 0;
            while (k > 0 && T.coda[k - 1] == ' ') T.coda[--k] = 0;
            char entra[96] = "";
            if (k > 24) snprintf(entra, sizeof entra, " · ascolta «%.21s…»", T.coda);
            else if (k > 0) snprintf(entra, sizeof entra, " · ascolta «%.24s»", T.coda);
            char a[64], vivo[256], resto[1024], gpu[16];
            barretta(a, sizeof a, val(s, iINT), 6);
            if (CORPO.gpu_tipo || CORPO.finto) snprintf(gpu, sizeof gpu, "%.0f%%", 100 * CORPO.gpu);
            else snprintf(gpu, sizeof gpu, "-");
            snprintf(vivo, sizeof vivo, " %s %s%s%s%s ", val(s, iBAT) > 0.3 ? T.g->cuore_on : T.g->cuore_off,
                     s[iATT] >= 0.5 ? "in ascolto" : "concentrato", entra, parla ? " · parla" : "",
                     m.attesa ? " · evento in attesa" : "");
            snprintf(resto, sizeof resto,
                     " %.1f giri/s  intenzione %s %.2f  abituazione %.2f  quiete %.0f s  umore %.2f  │  cpu %.0f%%  ram %.0f%%  gpu %s%s  senso %.2f  t %.0f s ",
                     dt_medio > 0 ? 1 / dt_medio : 0, a, val(s, iINT), val(s, iABI), val(s, iQUI), val(s, iUMO),
                     100 * CORPO.cpu, 100 * CORPO.ram, gpu, CORPO.finto ? " (imposto)" : "", m.senso, t_sim);
            componi_barra(vivo, resto);
            tui_pannello();
        }
        int stampa_ora = m.stampa_stato || (!T.on && !traccia && stampa > 0 && t_sim >= t_stampa);
        if (stampa_ora) {
            char riga[4096];
            size_t k = 0;
            if (t_sim - t_ult >= 0.2) k += snprintf(riga, sizeof riga, "%5.1f giri/s │", (giro - g_ult) / (t_sim - t_ult));
            else k += snprintf(riga, sizeof riga, "    — giri/s │");
            int ultimo = -1;
            for (int i = 0; i < r.n && k < sizeof riga - 64; i++) {
                int ru = r.ruolo[i];
                if (!del_nucleo(&r, i)) continue;
                if (!m.stampa_stato && ru != R_LAT && ru != R_VIS && ru != R_OUT) continue;
                if (ultimo >= 0 && ru != ultimo) k += snprintf(riga + k, sizeof riga - k, " │");
                k += snprintf(riga + k, sizeof riga - k, " %s %.2f", r.nome[i], s[i]);
                ultimo = ru;
            }
            scrivi(3, riga);
            if (!m.stampa_stato) {
                g_ult = giro;
                t_ult = t_sim;
                t_stampa = t_sim + 1 / stampa;
            }
            m.stampa_stato = 0;
        }
        if (f_uscite && t_sim >= t_uscite) {
            FILE *fu = fopen(f_uscite, "w");
            if (fu) {
                fprintf(fu, "t %.3f\n", t_sim);
                for (int i = 0; i < r.n; i++)
                    if (r.ruolo[i] == R_OUT && del_nucleo(&r, i)) fprintf(fu, "%s %.6f\n", r.nome[i], s[i]);
                fprintf(fu, "frase %s\n", frase);
                fclose(fu);
            }
            t_uscite = t_sim + 0.5;
        }

        /* 9. aspetta il prossimo colpo di clock */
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
    if (lfrase) {
        if (T.on) voce_fine();
        else scrivi(2, frase);
    }
    char cartella[4096];
    snprintf(cartella, sizeof cartella, "%s", f_stato);
    char *barra = strrchr(cartella, '/');
    if (barra) {
        *barra = 0;
        mkdir(cartella, 0755);
    }
    salva_stato(f_stato, &r, s, sincrono ? h : NULL);
    racconta(3, "si addormenta dopo %ld giri: memoria salvata in %s", giro, f_stato);
    tui_chiudi();
    if (porta.fd >= 0) close(porta.fd);
    for (int i = 0; i < T.nstorico; i++) free(T.storico[i]);
    free(copione);
    free(IO.circuito);
    free(s); free(s2); free(h); free(h2); free(hprec);
    free(r.nome); free(r.ruolo); free(r.hnome); free(r.step); free(r.narra);
    free(r.b1); free(r.b2); free(r.nascita);
    free(r.W1.inizio); free(r.W1.col); free(r.W1.val);
    free(r.W2.inizio); free(r.W2.col); free(r.W2.val);
    return 0;
}
