"""Esperimento 11 · Quando due impulsi possono incontrarsi. Eseguire con python3 -m experiments.exp11_incontro.

Generalizza la prova fra due fasi dell'esperimento 08. Due bit indipendenti b1 e b2
sovrascrivono l'unico neurone di A ai tick 0 e d. Dopo T tick una sonda legge uno o
più strati e deve dire se i due bit sono uguali.

Prima di fissare i pesi si calcola dalla sola topologia quali strati possono dipendere
da ciascun bit a ogni tick. Ne segue una previsione per ogni T:

- se la sonda non dipende da entrambi i bit, qualunque lettura deterministica indovina
  l'accordo in esattamente 2 casi su 4;
- altrimenti 4 su 4 è possibile e va dimostrato con pesi concreti.

La misura usa pesi casuali e la migliore lettura deterministica della sonda.
"""
import argparse
from itertools import product
from math import gcd

import numpy as np

from nucleo.anello import Anello, Denso

BIT = np.array([[-1., -1.], [-1., 1.], [1., -1.], [1., 1.]])
ACCORDO = BIT[:, 0] == BIT[:, 1]
FAMIGLIE = ("conteggio", "lineare", "tanh")
LARGHEZZA = 3  # gli strati diversi da A. A ha un solo neurone, così la scrittura lo copre tutto.


def fonti(L, collegamento=None):
    """Gli strati letti da ciascuno strato. Il collegamento (s, r) aggiunge l'arco s → r."""
    archi = [{(i - 1) % L} for i in range(L)]
    if collegamento is not None:
        s, r = collegamento
        archi[r].add(s)
    return archi


def collegamenti(L):
    """Tutti gli archi aggiuntivi distinti dall'anello, compresa la memoria locale s → s."""
    return [(s, r) for s, r in product(range(L), repeat=2) if r != (s + 1) % L]


def raggiungibili(L, d, collegamento=None, orizzonte=None):
    """Per ogni tempo t > d, gli strati che possono dipendere da b1 e da b2.

    Lo stato al tempo t è quello letto dopo t tick. Una scrittura al tempo t avviene
    prima del calcolo del tick t, quindi b2 sostituisce in A l'eventuale traccia di b1.
    Restituisce la lista dei tempi fino a orizzonte e l'indice da cui la coppia di
    insiemi si ripete, perché lo stato della raggiungibilità è finito.
    """
    archi = fonti(L, collegamento)

    def passo(R):
        return frozenset(i for i in range(L) if archi[i] & R)

    r1 = frozenset({0})
    for _ in range(d):
        r1 = passo(r1)
    r1, r2 = r1 - {0}, frozenset({0})
    storia, visti = [], {}
    t = d
    while True:
        r1, r2 = passo(r1), passo(r2)
        t += 1
        chiave = (r1, r2)
        if chiave in visti and (orizzonte is None or t > orizzonte):
            return storia, visti[chiave]
        visti.setdefault(chiave, len(storia))
        storia.append((t, r1, r2))


def previsione(L, d, collegamento=None, sonda=(0,), orizzonte=None):
    """Il primo tick in cui la sonda può dipendere da entrambi i bit, None se mai.

    Restituisce anche, per ogni T fino all'orizzonte, se l'accordo è calcolabile.
    """
    storia, inizio_ciclo = raggiungibili(L, d, collegamento, orizzonte)
    p = set(sonda)
    possibile = {t: bool(r1 & p) and bool(r2 & p) for t, r1, r2 in storia}
    primo = next((t for t, ok in possibile.items() if ok), None)
    return primo, possibile


def strati_casuali(rng, L, collegamento=None, famiglia="tanh"):
    """Pesi per una delle tre famiglie.

    conteggio: progettata. Un neurone per strato, pesi 1, lineare. A(T) = N1·b1 + N2·b2,
    dove Nk conta i cammini da b_k ad A. Pesi positivi non si cancellano, quindi Nk ≥ 1
    se e solo se il bit raggiunge A, e il margine fra accordo e disaccordo vale 2·min(N1, N2).
    lineare, tanh: pesi casuali generici, tre neuroni negli strati diversi da A.
    """
    archi = fonti(L, collegamento)
    larghezze = [1] * L if famiglia == "conteggio" else [1] + [LARGHEZZA] * (L - 1)
    strati = []
    for i in range(L):
        aggiuntivi = tuple((s - i) for s in sorted(archi[i]) if s != (i - 1) % L)
        ingressi = sum(larghezze[j % L] for j in [i - 1, *(i + k for k in aggiuntivi)])
        forma = (larghezze[i], ingressi)
        if famiglia == "conteggio":
            strati.append(Denso(np.ones(forma), np.zeros(1), None, aggiuntivi=aggiuntivi))
        elif famiglia == "lineare":
            W = rng.normal(0, 1 / np.sqrt(ingressi), forma)
            strati.append(Denso(W, np.zeros(larghezze[i]), None, aggiuntivi=aggiuntivi))
        else:
            W = rng.normal(0, 1.5 / np.sqrt(ingressi), forma)
            strati.append(Denso(W, rng.normal(0, 0.1, larghezze[i]), aggiuntivi=aggiuntivi))
    return strati


def periodo(L, collegamento=None):
    """Massimo comun divisore delle lunghezze dei cammini chiusi che passano da A."""
    archi = fonti(L, collegamento)
    g, R = 0, {0}
    for t in range(1, 2 * L * L + 1):
        R = {j for j in range(L) if archi[j] & R}
        if 0 in R:
            g = gcd(g, t)
    return g


def migliore_lettura(valori):
    """Accuratezza della migliore funzione deterministica dei valori letti, e margine.

    I casi con valori identici sono indistinguibili per qualunque lettura. Il margine
    è la distanza minima fra un caso di accordo e uno di disaccordo.
    """
    gruppi = {}
    for v, a in zip(map(tuple, valori), ACCORDO):
        gruppi.setdefault(v, []).append(a)
    corrette = sum(max(sum(g), len(g) - sum(g)) for g in gruppi.values())
    si, no = valori[ACCORDO], valori[~ACCORDO]
    margine = np.min(np.max(np.abs(si[:, None, :] - no[None, :, :]), axis=-1))
    return corrette, float(margine)


def misura(L, d, collegamento, sonde, T_max, rng, famiglia="tanh", ordine_casuale=False):
    """Esegue le quattro coppie di bit insieme. Per ogni sonda e ogni T > d, la lettura migliore."""
    strati = strati_casuali(rng, L, collegamento, famiglia)
    a = Anello(strati, [np.zeros((4, s.uscite)) for s in strati])
    esiti = {sonda: {} for sonda in sonde}
    for t in range(T_max):
        impulsi = {0: {(0, 0): BIT[:, 0]}, d: {(0, 0): BIT[:, 1]}}.get(t)
        a.tick(impulsi, ordine=rng.permutation(L) if ordine_casuale else None)
        if a.t > d:
            stato = a.leggi()
            for sonda in sonde:
                esiti[sonda][a.t] = migliore_lettura(np.concatenate([stato[i] for i in sonda], axis=1))
    return esiti


def sonde_di(L):
    return [(0,)] + [(0, k) for k in range(1, L)]


def configurazioni(lunghezze):
    for L in lunghezze:
        for d in range(1, 2 * L + 1):
            for c in [None, *collegamenti(L)]:
                yield L, d, c


def campagna(lunghezze=range(2, 7), semi=1, giri=3):
    """Previsione prima, misura poi. Conta violazioni e mancati successi."""
    conteggi = dict(configurazioni=0, prove=0, violazioni=0, mancati=0, possibili=0)
    margini = {f: [] for f in FAMIGLIE}
    riassunto = {}
    for L, d, c in configurazioni(lunghezze):
        T_max = d + giri * L
        sonde = sonde_di(L)
        attese = {s: previsione(L, d, c, s, T_max) for s in sonde}
        for famiglia, seme in product(FAMIGLIE, range(semi)):
            if famiglia == "conteggio" and seme:
                continue
            rng = np.random.default_rng([L, d, 0 if c is None else 1 + c[0] * L + c[1], seme,
                                         FAMIGLIE.index(famiglia)])
            esiti = misura(L, d, c, sonde, T_max, rng, famiglia, ordine_casuale=True)
            for sonda in sonde:
                _, possibile = attese[sonda]
                for T, (corrette, margine) in esiti[sonda].items():
                    conteggi["prove"] += 1
                    if possibile[T]:
                        conteggi["possibili"] += 1
                        margini[famiglia].append(margine)
                        conteggi["mancati"] += corrette != 4
                    else:
                        conteggi["violazioni"] += corrette != 2
        conteggi["configurazioni"] += 1
        for sonda in sonde:
            chiave = (L, "nessuno" if c is None else "con arco", "A" if sonda == (0,) else "A e un'altra fase")
            finiti = riassunto.setdefault(chiave, [0, 0])
            finiti[0] += attese[sonda][0] is not None
            finiti[1] += 1
    return conteggi, margini, riassunto


def regola_senza_arco(L, d, sonda):
    """Forma chiusa nell'anello semplice. Restituisce T* o None.

    b1 sta nello strato t mod L e b2 nello strato (t - d) mod L. Se d è multiplo di L,
    b2 sovrascrive b1 in A. Altrimenti i due bit occupano strati diversi a ogni tick
    e si incontrano solo se la sonda legge due fasi a distanza d (o L - d).
    """
    if d % L == 0:
        return None
    p = set(sonda)
    return next((t for t in range(d + 1, d + 2 * L + 1)
                 if t % L in p and (t - d) % L in p), None)


def tabella_posizioni(L=4, d=1):
    print(f"T* per L = {L}, d = {d}, sonda su A · riga: origine dell'arco, colonna: destinazione")
    nomi = "ABCDEFGH"[:L]
    print("     " + "".join(f"{n:>8}" for n in nomi))
    for s in range(L):
        celle = []
        for r in range(L):
            if r == (s + 1) % L:
                celle.append("anello")
            else:
                t, _ = previsione(L, d, (s, r))
                celle.append("mai" if t is None else str(t))
        print(f"  {nomi[s]} →" + "".join(f"{x:>8}" for x in celle))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--semi", type=int, default=1, help="semi per famiglia di pesi")
    parser.add_argument("--L-max", type=int, default=6)
    args = parser.parse_args()
    lunghezze = range(2, args.L_max + 1)

    for L in lunghezze:
        for d in range(1, 2 * L + 1):
            for sonda in sonde_di(L):
                assert previsione(L, d, None, sonda)[0] == regola_senza_arco(L, d, sonda)
    print("Anello semplice: la raggiungibilità coincide con la forma chiusa. Con la sola sonda su A")
    print("i due bit non si incontrano mai. Con una seconda fase k si incontrano solo se d ≡ ±k (mod L).\n")

    eccezioni = sum((previsione(L, d, c)[0] is not None) != (d % periodo(L, c) == 0)
                    for L, d, c in configurazioni(range(2, 9)) if c is not None)
    print("Con un arco aggiuntivo e L fino a 8, i bit si incontrano in A se e solo se d è multiplo")
    print(f"del periodo del grafo · eccezioni: {eccezioni}")
    if eccezioni:
        raise SystemExit("la legge del periodo è stata smentita")
    tabella_posizioni()
    print()
    conteggi, margini, riassunto = campagna(lunghezze, args.semi)
    print("Configurazioni con T* finito (sull'orizzonte del ciclo della raggiungibilità)")
    for (L, arco, sonda), (finiti, totale) in sorted(riassunto.items()):
        print(f"  L = {L} · {arco:8} · sonda su {sonda:18} {finiti:4d}/{totale}")
    print()
    print(f"{conteggi['configurazioni']} configurazioni (L, d, arco) · {conteggi['prove']} letture "
          f"con pesi a conteggio, lineari e tanh, ordine di calcolo casuale a ogni tick")
    print(f"  letture in cui la topologia esclude l'accordo: {conteggi['prove'] - conteggi['possibili']}, "
          f"sopra 2/4: {conteggi['violazioni']}")
    print(f"  letture in cui la topologia lo permette: {conteggi['possibili']}, "
          f"sotto 4/4: {conteggi['mancati']}")
    print("  margine fra accordo e disaccordo nelle letture possibili · minimo, 5° percentile, quota sotto 1e-3")
    for famiglia, v in margini.items():
        v = np.array(v)
        print(f"    {famiglia:9} {v.min():9.2e} {np.percentile(v, 5):9.2e} {np.mean(v < 1e-3):7.1%}")
    if np.min(margini["conteggio"]) < 2:
        raise SystemExit("la costruzione a conteggio non ha il margine atteso")
    if conteggi["violazioni"] or conteggi["mancati"]:
        raise SystemExit("la previsione topologica è stata smentita")


if __name__ == "__main__":
    main()
