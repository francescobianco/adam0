"""
Adam0 - banco degli esperimenti.

Server locale senza dipendenze oltre a numpy/scipy: serve la pagina in webapp/static e
un'API JSON che fa girare le reti VERE degli esperimenti (nessuna reimplementazione in JS).
Per i labirinti la pagina chiede alla rete un giro dell'anello alla volta, come un debugger.

    python3 webapp/server.py [--port 8000] [--no-browser]
"""
import argparse
import json
import sys
import threading
import webbrowser
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent))
sys.path.insert(0, str(ROOT.parent / "experiments"))

from webapp import laboratorio  # noqa: E402
import exp01_loop_232 as e1  # noqa: E402
import exp02_strict_chaotic as e2  # noqa: E402
import exp03_cut_point as e3  # noqa: E402
import exp04_maze as e4  # noqa: E402
import exp05_maze_key as e5  # noqa: E402
import exp06_number_memory as e6  # noqa: E402
import exp07_sine_clock as e7  # noqa: E402

DIR_NAMES = ["N", "E", "S", "O"]
NET4 = e4.build_network()
NET5 = e5.build_network()
NET6, LABELS6 = e6.build_network()
NET7 = e7.build_phase_network()
NET7R = e7.build_reflex_network()


def rng_from(body):
    seed = body.get("seed")
    return np.random.default_rng(None if seed is None else int(seed))


def series(name, arr):
    return {"name": name, "values": [None if not np.isfinite(v) else round(float(v), 6) for v in arr]}


# ---------------------------------------------------------------- esperimenti 01-03
def api_exp01(body):
    rng = rng_from(body)
    T = int(body.get("T", 60))
    th = rng.normal(0, 2.0, 17)
    x0 = rng.uniform(-1, 1, 2)
    y_d, _, _ = e1.run_loop(th, x0, e1.I2, T)
    y_n, _, _ = e1.run_loop(th, x0, e1.S, T)
    y_b, _, _ = e1.run_loop(e1.crossed_from_direct_relabel_inputs(th), e1.S @ x0, e1.S, T)
    y_a, _, _ = e1.run_loop(e1.crossed_from_direct_relabel_outputs(th), x0, e1.S, T)
    panels = []
    for k in range(2):
        panels.append({
            "title": f"O{k + 1}",
            "series": [series("diretta", y_d[:, k]),
                       series("incrociata, stessi pesi", y_n[:, k]),
                       series("incrociata, pesi B", y_b[:, k])],
        })
    return {
        "panels": panels,
        "facts": [
            ["errore incrociata con stessi pesi", f"{np.abs(y_n - y_d).max():.3f}"],
            ["errore costruzione A (O1↔O2)", f"{np.abs(y_a - y_d @ e1.S.T).max():.1e}"],
            ["errore costruzione B", f"{np.abs(y_b - y_d).max():.1e}"],
        ],
    }


def api_exp02(body):
    rng = rng_from(body)
    T, T_fit = int(body.get("T", 60)), 40
    while True:
        th = rng.normal(0, 3.0, 17)
        x0 = rng.uniform(-1, 1, 2)
        lam = e2.lyapunov(th, x0, n_skip=200, n=800)
        if lam > 0.02:
            break
    y, _, _ = e1.run_loop(th, x0, e1.I2, T_fit + 1000)
    X = np.vstack([x0, (e1.S @ y[:-1].T).T])
    thc = e2.fit_points(X[:T_fit], y[:T_fit], e1.crossed_from_direct_relabel_inputs(th), 4, rng)
    y_c, _, _ = e1.run_loop(thc, x0, e1.S, T)
    e_test = np.abs(e2.g_batch(thc, X[T_fit:]) - y[T_fit:]).max()
    bad = np.abs(y_c - y[:T]).max(axis=1) > 1e-3
    t_shadow = int(np.argmax(bad)) if bad.any() else T
    return {
        "panels": [{"title": f"O{k + 1}",
                    "series": [series("diretta", y[:T, k]),
                               series("incrociata, pesi cercati", y_c[:, k])]} for k in range(2)],
        "facts": [
            ["esponente di Lyapunov", f"{lam:.3f}"],
            ["errore a un passo su punti nuovi", f"{e_test:.1e}"],
            ["passi in cui restano vicine (< 1e-3)", str(t_shadow)],
        ],
    }


def api_exp03(body):
    rng = rng_from(body)
    T = int(body.get("T", 60))
    th = rng.normal(0, 3.0, 17)
    x0 = rng.uniform(-1, 1, 2)
    W1, b1, W2, b2 = e1.unpack(th)
    o, h, _ = e1.run_loop(th, x0, e1.I2, T)
    h323, o323 = e3.run_loop_323(W1, b1, W2, b2, np.tanh(W1 @ x0 + b1), T)
    panels = [{"title": f"H{k + 1}",
               "series": [series("2-3-2, nascosto", h[:, k]),
                          series("3-2-3, uscita", h323[:, k])]} for k in range(3)]
    err = max(np.abs(h323 - h).max(), np.abs(o323 - o).max())
    return {"panels": panels, "facts": [["errore massimo tra i due tagli", f"{err:.1e}"]]}


# ---------------------------------------------------------------- etichette dei neuroni nascosti
def describe(idx, regions):
    for name, (start, size) in regions.items():
        if start <= idx < start + size:
            j = idx - start
            if size == 64:
                return name, divmod(j, 8)
            if size == 4:
                return name, DIR_NAMES[j]
            return name, None
    return "?", None


def hidden_label(W1, W2, k, regions):
    conds, effects = [], []
    for i in np.flatnonzero(W1[k]):
        name, arg = describe(int(i), regions)
        on = W1[k, i] > 0
        if name == "M":
            conds.append(f"muro in {arg}" if on else f"libero in {arg}")
        elif name == "P":
            conds.append(f"sono in {arg}")
        elif name == "D":
            conds.append(f"guardo {arg}")
        elif name == "K":
            conds.append(f"chiave in {arg}")
        else:
            conds.append(name if on else f"non {name}")
    for i in np.flatnonzero(W2[:, k]):
        name, arg = describe(int(i), regions)
        if name == "P":
            effects.append(f"vado in {arg}")
        elif name == "D":
            effects.append(f"guardo {arg}")
        elif name in ("M", "K"):
            effects.append(f"copio {name}{arg}")
        elif name == "R":
            effects.append(f"passo {arg}")
        elif name == "VOCE":
            effects.append(f"VOCE {W2[i, k]:+.0f}")
        else:
            effects.append(name)
    kind = ("copia della foto" if len(conds) == 1 and conds[0].startswith(("muro", "chiave"))
            else "mossa" if any(e.startswith("vado") for e in effects) and not
            any(e == "STOP" for e in effects) else "regola")
    return {"kind": kind, "if": " ∧ ".join(conds), "then": ", ".join(effects)}


REG4 = {"M": (e4.iM, 64), "P": (e4.iP, 64), "D": (e4.iD, 4), "R": (e4.iR, 4),
        "STOP": (e4.iSTOP, 1), "VOCE": (e4.iVOCE, 1)}
REG5 = {"M": (e5.iM, 64), "K": (e5.iK, 64), "P": (e5.iP, 64), "D": (e5.iD, 4), "R": (e5.iR, 4),
        "STOP": (e5.iSTOP, 1), "CHIAVE": (e5.iCHIAVE, 1), "VOCE": (e5.iVOCE, 1)}


def decode(s, regions):
    out = {}
    for name, (start, size) in regions.items():
        v = s[start:start + size]
        if name == "P":
            on = np.flatnonzero(v > 0.5)
            out["pos"] = list(divmod(int(on[0]), 8)) if len(on) else None
        elif name in ("D", "R"):
            on = np.flatnonzero(v > 0.5)
            out[name] = DIR_NAMES[int(on[0])] if len(on) else None
        elif name in ("M", "K"):
            continue
        elif name == "VOCE":
            out[name] = round(float(v[0]), 3)
        else:
            out[name] = bool(v[0] > 0.5)
    return out


def step_payload(net, s, regions, loop_step):
    W1, b1, W2, _ = net
    h = (W1 @ s + b1) > 0
    s2 = loop_step(net, s)
    fired = [hidden_label(W1, W2, int(k), regions) for k in np.flatnonzero(h)]
    shown = [f for f in fired if f["kind"] != "copia della foto"]
    return {
        "state": s2.tolist(),
        "decoded": decode(s2, regions),
        "hidden_total": int(W1.shape[0]),
        "hidden_active": int(h.sum()),
        "copies_active": len(fired) - len(shown),
        "fired": shown,
    }


# ---------------------------------------------------------------- esperimento 04
def api_exp04_new(body):
    rng = rng_from(body)
    maze = e4.random_maze(rng)
    s = e4.initial_state(maze)
    return {"maze": maze.astype(int).tolist(), "state": s.tolist(), "decoded": decode(s, REG4),
            "n_state": e4.N_STATE, "n_hidden": int(NET4[0].shape[0]),
            "entry": list(e4.ENTRY), "exit": list(e4.EXIT)}


def api_exp04_step(body):
    return step_payload(NET4, np.array(body["state"], float), REG4, e4.loop_step)


# ---------------------------------------------------------------- esperimento 05
def api_exp05_input(body):
    rng = rng_from(body)
    with_key = bool(body.get("key", True))
    maze = e5.random_maze(rng)
    key = e5.random_key(maze, rng) if with_key else None
    prev = body.get("state")
    if prev is None:
        regions = list(e5.REGIONS.keys())  # il primissimo input scrive tutto
        s0 = np.zeros(e5.N_STATE)
    else:
        regions = [r for r in body.get("regions", list(e5.REGIONS.keys())) if r in e5.REGIONS]
        s0 = np.array(prev, float)
    s = e5.write_input(s0, e5.photo(maze, key), regions)
    written = sum(len(e5.REGIONS[r]) for r in regions)
    return {"maze": maze.astype(int).tolist(), "key": list(key) if key else None,
            "state": s.tolist(), "decoded": decode(s, REG5),
            "n_state": e5.N_STATE, "n_hidden": int(NET5[0].shape[0]),
            "entry": list(e5.ENTRY), "exit": list(e5.EXIT), "written": regions,
            "memory_pct": round(100.0 * (e5.N_STATE - written) / e5.N_STATE, 1)}


def api_exp05_step(body):
    return step_payload(NET5, np.array(body["state"], float), REG5, e5.loop_step)


# ---------------------------------------------------------------- esperimento 06
def decode6(s):
    col, lev = e6.read_light(s)
    reg = s[e6.iM:e6.iM + e6.N_DIG * e6.N_AGE].reshape(e6.N_DIG, e6.N_AGE)
    x = np.flatnonzero(s[e6.iX:e6.iX + e6.N_DIG] > 0.5)
    return {"color": col, "level": lev, "F": bool(s[e6.iF] > 0.5),
            "X": int(x[0]) if len(x) else None, "M": reg.astype(int).tolist()}


def api_exp06_new(body):
    s = np.zeros(e6.N_STATE)
    return {"state": s.tolist(), "decoded": decode6(s), "n_state": e6.N_STATE,
            "n_hidden": int(NET6[0].shape[0]), "levels": e6.N_LEV}


def api_exp06_input(body):
    d = int(body["digit"])
    if not 0 <= d < e6.N_DIG:
        raise ValueError("la cifra deve essere tra 0 e 9")
    s = e6.write_input(np.array(body["state"], float), d)
    return {"state": s.tolist(), "decoded": decode6(s)}


def api_exp06_step(body):
    s, h = e6.loop_step(NET6, np.array(body["state"], float))
    active = np.flatnonzero(h > 0.5)
    labels = [LABELS6[k] for k in active]
    shown = [lab for lab in labels if not lab.startswith("registro fermo")]
    return {"state": s.tolist(), "decoded": decode6(s), "hidden_active": int(len(active)),
            "hidden_total": int(NET6[0].shape[0]), "holds": len(labels) - len(shown),
            "fired": shown}


# ---------------------------------------------------------------- esperimento 07
def api_exp07_new(body):
    return {"phase": np.zeros(e7.N_STATE).tolist(), "naive": [1.0, 0.0],
            "reflex": np.zeros(e7.N_REFLEX).tolist(),
            "n_hidden": int(NET7[0].shape[0]), "n_hidden_reflex": int(NET7R[0].shape[0]),
            "f": e7.F_HZ, "design_rate": e7.DESIGN_RATE, "max_dt": e7.MAX_DT, "t_max": e7.T_MAX}


def api_exp07_step(body):
    dt = float(body["dt"])
    s, h = e7.phase_step(NET7, e7.write_dt(np.array(body["phase"], float), dt))
    nv = e7.naive_step(np.array(body["naive"], float))
    rs, rh = e7.reflex_step(NET7R, e7.write_t(np.array(body["reflex"], float), float(body["t"])))
    return {"phase": s.tolist(), "naive": nv.tolist(), "reflex": rs.tolist(), "sin": float(s[e7.iSIN]),
            "y_reflex": float(rs[e7.rSIN]), "reflex_active": int((rh > 0).sum()), "reflex_total": int(len(rh)),
            "phi": float(s[e7.iPHI]), "y_naive": float(nv[1]),
            "dt_used": float(min(max(dt, 0.0), e7.MAX_DT)),
            "hidden_active": int((h > 0).sum()), "hidden_total": int(len(h))}


ROUTES = {
    "/api/exp01": api_exp01, "/api/exp02": api_exp02, "/api/exp03": api_exp03,
    "/api/exp04/new": api_exp04_new, "/api/exp04/step": api_exp04_step,
    "/api/exp05/input": api_exp05_input, "/api/exp05/step": api_exp05_step,
    "/api/exp06/new": api_exp06_new, "/api/exp06/input": api_exp06_input,
    "/api/exp06/step": api_exp06_step,
    "/api/exp07/new": api_exp07_new, "/api/exp07/step": api_exp07_step,
    "/api/exp08/step": laboratorio.sincrono,
    "/api/laboratorio": laboratorio.informazioni,
    "/api/exp09/step": laboratorio.trapianto,
    "/api/exp10/turn": laboratorio.dialogo,
    "/api/exp11/run": laboratorio.incontro,
}


class Handler(SimpleHTTPRequestHandler):
    def __init__(self, *a, **kw):
        super().__init__(*a, directory=str(ROOT / "static"), **kw)

    def log_message(self, fmt, *args):
        pass

    def do_POST(self):
        fn = ROUTES.get(self.path)
        if fn is None:
            self.send_error(404)
            return
        try:
            n = int(self.headers.get("Content-Length", 0))
            body = json.loads(self.rfile.read(n) or b"{}")
            data = json.dumps(fn(body)).encode()
            code = 200
        except Exception as ex:  # l'errore torna alla pagina, non abbatte il server
            data = json.dumps({"error": f"{type(ex).__name__}: {ex}"}).encode()
            code = 500
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--no-browser", action="store_true")
    a = ap.parse_args()
    srv = ThreadingHTTPServer(("127.0.0.1", a.port), Handler)
    url = f"http://127.0.0.1:{a.port}/"
    print(f"Adam0 · banco degli esperimenti su {url}  (Ctrl+C per fermare)")
    if not a.no_browser:
        threading.Timer(0.5, lambda: webbrowser.open(url)).start()
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
