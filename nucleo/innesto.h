#ifndef ADAM0_INNESTO_H
#define ADAM0_INNESTO_H

/* La memoria ricorrente rimane nei buffer S e H della rete. */
typedef struct Innesto Innesto;
Innesto *innesto_carica(const char *file);
void innesto_calcola(const Innesto *innesto, double cpu, double ram, double evento,
                     const double z[3], double prossimo[3]);

#endif
