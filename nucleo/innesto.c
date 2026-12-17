/* Profilo binario locale ADAM0-I1, prodotto da nucleo/esporta.py.
 * Il formato portatile del donatore resta safetensors. Pesi e adattatori sono fissi.
 */
#include "innesto.h"
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

enum { D = 896, M = 4864 };
struct Innesto {
    float A[D][7], norma[D], gate[M][D], up[M][D], down[D][M], B[3][D];
};

Innesto *innesto_carica(const char *file)
{
    const uint16_t uno = 1;
    if (*(const unsigned char *)&uno != 1 || sizeof(float) != 4) return NULL;
    FILE *f = fopen(file, "rb");
    if (!f) return NULL;
    char magic[8];
    Innesto *p = malloc(sizeof *p);
    if (!p || fread(magic, 1, 8, f) != 8 || memcmp(magic, "ADAM0-I1", 8) ||
        fread(p, sizeof *p, 1, f) != 1 || fgetc(f) != EOF) {
        free(p);
        p = NULL;
    }
    fclose(f);
    return p;
}

/* Le dimensioni interne sono multiple di otto. Somme indipendenti per il SIMD. */
static float prodotto(const float *a, const float *b, int n)
{
    float s[8] = {0};
    for (int i = 0; i < n; i += 8)
        for (int j = 0; j < 8; j++) s[j] += a[i+j] * b[i+j];
    float totale = 0;
    for (int j = 0; j < 8; j++) totale += s[j];
    return totale;
}

void innesto_calcola(const Innesto *p, double cpu, double ram, double evento,
                     const double z[3], double prossimo[3])
{
    float x[7] = {2*cpu-1, 2*ram-1, evento, z[0], z[1], z[2], 1};
    float a[3] = {0.8f*x[3] + 0.45f*x[0], 0.8f*x[4] + 0.45f*x[1], 0.8f*x[5]};
    if (p) {
        float u[D], h[M], v[D];
        for (int i = 0; i < D; i++) {
            u[i] = 0;
            for (int j = 0; j < 7; j++) u[i] += p->A[i][j] * x[j];
        }
        float rms = sqrtf(prodotto(u, u, D) / D + 1e-6f);
        for (int i = 0; i < D; i++) u[i] = u[i] / rms * p->norma[i];
        for (int i = 0; i < M; i++) {
            float g = prodotto(p->gate[i], u, D);
            h[i] = (g / (1 + expf(-g))) * prodotto(p->up[i], u, D);
        }
        for (int i = 0; i < D; i++) v[i] = prodotto(p->down[i], h, M);
        for (int j = 0; j < 3; j++) a[j] += prodotto(p->B[j], v, D);
    }
    for (int j = 0; j < 3; j++) prossimo[j] = tanhf(a[j]);
}
