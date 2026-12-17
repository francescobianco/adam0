"use strict";

/* Adam0 · banco degli esperimenti.
   Ogni esperimento è un banco di laboratorio: componenti con pin, collegati da fili.
   Le reti girano sul server (Python): la pagina chiede un giro dell'anello alla volta. */

const ARROW = { N: "↑", E: "→", S: "↓", O: "←" };
const DIRS = ["N", "E", "S", "O"];

// ------------------------------------------------------------------ utilità DOM
const $ = (sel, root = document) => root.querySelector(sel);
function el(tag, attrs = {}, ...kids) {
  const n = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs)) {
    if (v == null) continue;
    if (k === "class") n.className = v;
    else if (k === "text") n.textContent = v;
    else if (k === "style") n.setAttribute("style", v);
    else if (k.startsWith("on")) n.addEventListener(k.slice(2), v);
    else n.setAttribute(k, v);
  }
  for (const c of kids) if (c != null && c !== false) n.append(c);
  return n;
}
function svgEl(tag, attrs = {}) {
  const n = document.createElementNS("http://www.w3.org/2000/svg", tag);
  for (const [k, v] of Object.entries(attrs)) n.setAttribute(k, v);
  return n;
}
async function api(path, body = {}) {
  const r = await fetch(path, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) });
  const data = await r.json();
  if (data.error) throw new Error(data.error);
  return data;
}

// ------------------------------------------------------------------ esperimenti
const EXPERIMENTS = [
  { id: "01", name: "Chiusura diretta e incrociata", time: "perpetua", mem: false,
    desc: "Rete 2-3-2 con tanh. Chiudere l'anello incrociato con gli stessi pesi cambia l'evoluzione; con i pesi B (colonne d'ingresso scambiate, input iniziale scambiato) l'oscilloscopio mostra la stessa curva.",
    tca: { cut: "O", n: 2, I: 2, O: 2, IO: 2 }, build: benchCurves },
  { id: "02", name: "Versione stretta con Lyapunov positivo", time: "perpetua", mem: false,
    desc: "Si cercano pesi per la chiusura incrociata che con lo stesso input diano gli stessi O1 e O2. Un piccolo errore può crescere in pochi giri. Anche un ciclo instabile può superare la soglia di Lyapunov. Il calcolo richiede qualche secondo.",
    tca: { cut: "O", n: 2, I: 2, O: 2, IO: 2 }, build: benchCurves },
  { id: "03", name: "Il punto di taglio è arbitrario", time: "perpetua", mem: false,
    desc: "Lo stesso anello tagliato sugli output è una 2-3-2, tagliato sui nascosti è una 3-2-3 con gli stessi pesi. Le due curve coincidono esattamente.",
    tca: { cut: "H (3-2-3)", n: 3, I: 3, O: 3, IO: 3 }, build: benchCurves },
  { id: "04", name: "Labirinto: il raccontatore", time: "troncabile", mem: false,
    desc: "Il generatore manda la foto 8×8 di un labirinto. A ogni colpo di clock la rete chiusa fa un giro e racconta un passo; all'uscita si zittisce (punto fisso). Pesi costruiti: regola della mano destra.",
    tca: { cut: "stato", n: 138, I: 138, O: 4, IO: 4, label: "ogni input scrive tutto" }, build: benchMaze },
  { id: "05", name: "Labirinto con chiave e maschera", time: "troncabile", mem: true,
    desc: "L'uscita si apre solo con la chiave. Tra il generatore e la rete c'è la maschera di scrittura: decide quali neuroni il nuovo input sovrascrive. Quelli non scritti sono la memoria.",
    tca: { cut: "stato", n: 203, I: 202, O: 4, IO: 4, label: "maschera: tutto tranne CHIAVE" }, build: benchMaze, withKey: true },
  { id: "06", name: "Memoria dei numeri", time: "troncabile", mem: true,
    desc: "Digita una cifra. La luce si accende rossa se la cifra era tra gli ultimi 3 input, gialla se tra gli ultimi 10, verde altrimenti, e poi sfuma un livello per giro. L'input scrive solo la cifra: il registro dei numeri è memoria latente.",
    tca: { cut: "stato", n: 124, I: 11, O: 13, IO: 0, label: "l'input scrive X e F" }, build: benchNumbers },
  { id: "07", name: "Sinusoide a 2 Hz indipendente dal clock", time: "perpetua", mem: true,
    desc: "Tre generatori sullo stesso clock. Con memoria: riceve il tempo trascorso DT e lo accumula in una fase. Senza memoria: riceve il tempo assoluto T e calcola il seno solo da quello, ma copre solo 30 s. Ingenuo: conta i giri, è a 2 Hz solo a 20 giri/s. Muovi la velocità del clock.",
    tca: { cut: "stato (rete con memoria)", n: 3, I: 1, O: 1, IO: 0, Ic: 1, label: "memoria effettiva: solo φ (33%)" }, build: benchSine },
  { id: "08", name: "Propagazione sincrona", time: "perpetua", mem: true,
    desc: "Ogni tick sposta un segnale di un solo strato. Inietta un secondo impulso prima che il primo sia tornato. Puoi invertire l’ordine dei calcoli e controllare che il percorso resti lo stesso.",
    tca: { cut: "tutti gli strati", n: 35, I: 4, O: 4, IO: 4, label: "una porta per strato" }, build: benchSync },
  { id: "09", name: "Trapianto di un circuito", time: "perpetua", mem: true,
    desc: "Al momento dell’evento la rete riceve due carichi. Cambia i valori e osserva per quanto tempo il registro ne conserva il segno rispetto al 50%. Confronta il blocco di Qwen con il controllo casuale.",
    tca: { cut: "S con il registro", n: 872, I: 5, O: 3, IO: 0, Ic: 3, label: "CPU, RAM, DT ed evento" }, build: benchGraft },
  { id: "10", name: "Il dialogo e il segnale", time: "perpetua", mem: true,
    desc: "Parla con il nucleo in tempo simulato. Una replica può superare il confronto passivo. Chiedi ad Adam0 di cambiare il ritmo per vedere se il ritorno segue la sua azione.",
    tca: { cut: "S", IO: 0, label: "due tick per giro" }, build: benchSelf },
  { id: "11", name: "Quando due impulsi si incontrano", time: "perpetua", mem: true,
    desc: "Due bit sovrascrivono A a distanza di d tick. La topologia prevede, prima dei pesi, da quale tick una sonda può dire se sono uguali. Sposta l’arco aggiuntivo, cambia la distanza e confronta la previsione con la lettura migliore.",
    tca: { cut: "A", n: 1, I: 1, O: 1, IO: 1, label: "un neurone scritto e letto" }, build: benchMeet },
];

// ------------------------------------------------------------------ teoria della mente: badge e barra
const TCA_REGIONS = [
  { key: "e", name: "eco", hint: "scritti e letti" },
  { key: "s", name: "ingresso puro", hint: "scritti, non letti" },
  { key: "v", name: "memoria visibile", hint: "letti, non scritti" },
  { key: "l", name: "memoria latente", hint: "né scritti né letti" },
];
const pct = (x) => { const v = 100 * x; return `${Math.abs(v - Math.round(v)) < 0.05 ? Math.round(v) : v.toFixed(1)}%`; };
function fractions(t) {
  const e = t.IO / t.n, s = (t.I - t.IO) / t.n, v = (t.O - t.IO) / t.n;
  return { e, s, v, l: Math.max(0, 1 - e - s - v), iota: t.I / t.n, omega: t.O / t.n, sigma: e, mu: 1 - t.I / t.n };
}
function renderClass(exp, t) {
  const f = fractions(t);
  const memory = f.mu > 0;
  $("#exp-badges").replaceChildren(
    el("span", { class: `badge time-${exp.time}`, title: exp.time === "troncabile" ? "Il prodotto è un racconto finito, poi la rete tace." : "Il prodotto è il funzionamento continuo.", text: exp.time === "troncabile" ? "Troncabile" : "Perpetua" }),
    el("span", { class: `badge ${memory ? "mem-yes" : "mem-no"}`, text: memory ? "Con memoria" : "Senza memoria" }),
    el("span", { class: `badge ${t.Ic ? "in-cont" : "in-dem"}`, title: t.Ic ? "Una parte dello stato è riscritta dal mondo a ogni giro." : "Lo stato è scritto solo quando arriva un evento.",
      text: t.Ic ? `input continuo ${pct(t.Ic / t.n)}` : "input a richiesta" }),
    el("span", { class: "badge neutral", text: `taglio: ${t.cut} · n = ${t.n}` }),
    ...(t.label ? [el("span", { class: "badge neutral", text: t.label })] : []));
  const bar = el("div", { class: "tca-bar", role: "img", "aria-label": TCA_REGIONS.map((r) => `${r.name} ${pct(f[r.key])}`).join(", ") });
  TCA_REGIONS.forEach((r, i) => {
    if (f[r.key] > 0) bar.append(el("span", { class: "tca-seg", style: `flex-grow:${f[r.key]};background:var(--series-${[1, 2, 3, 4][i]})`, title: `${r.name}: ${pct(f[r.key])} (${r.hint})` }));
  });
  const leg = el("div", { class: "tca-legend" }, ...TCA_REGIONS.map((r, i) => el("span", { class: "key", title: r.hint },
    el("i", { style: `background:var(--series-${i + 1})` }), el("b", { text: pct(f[r.key]) }), el("span", { class: "nm", text: r.name }))));
  const idx = el("div", { class: "tca-idx" }, ...[["ι ingresso", f.iota], ["ω uscita", f.omega], ["σ sovrapp.", f.sigma], ["μ memoria", f.mu]]
    .map(([k, v]) => el("span", {}, `${k} `, el("b", { text: pct(v) }))));
  $("#exp-tca").replaceChildren(el("div", { class: "tca" }, el("div", { class: "tca-title", text: "Teoria della mente · configurazione d'anello" }), bar, leg, idx));
}

// ------------------------------------------------------------------ banco: componenti, pin, fili
function makeBench(root, height) {
  const bench = el("div", { class: "bench", style: `height:${height}px` });
  const svg = svgEl("svg", { class: "wires" });
  bench.append(svg, el("div", { class: "wire-legend" },
    el("span", {}, el("i", { style: "background:var(--series-1)" }), "dati"),
    el("span", {}, el("i", { style: "background:var(--series-4)" }), "clock"),
    el("span", {}, el("i", { style: "background:var(--series-3)" }), "uscita"),
    el("span", {}, el("i", { style: "background:var(--text-secondary)" }), "sonda")));
  root.append(bench);
  const wires = [];

  function comp({ x, y, w, kind, cls, title, pins = [] }, ...body) {
    const c = el("div", { class: `comp ${cls}`, style: `left:${x}px;top:${y}px;width:${w}px` },
      el("div", { class: "comp-head" }, el("span", { class: "comp-kind", text: kind }), el("span", { class: "comp-title", text: title })),
      el("div", { class: "comp-body" }, ...body));
    for (const p of pins) {
      const pos = p.side === "left" || p.side === "right" ? `top:${p.at * 100}%` : `left:${p.at * 100}%`;
      c.append(el("span", { class: `pin ${p.side}`, style: pos, "data-pin": p.id }));
      if (p.label) c.append(el("span", { class: `pin-label ${p.side}`, style: pos, text: p.label }));
    }
    bench.append(c);
    return c;
  }

  function wire(from, to, kind) {
    const base = svgEl("path", { class: `wire ${kind}` });
    const flow = svgEl("path", { class: "flow" });
    svg.append(base, flow);
    const w = { from, to, base, flow, timer: null };
    wires.push(w);
    return {
      pulse(ms = 500) { flow.classList.add("on"); clearTimeout(w.timer); w.timer = setTimeout(() => flow.classList.remove("on"), ms); },
      set(on) { flow.classList.toggle("on", on); },
    };
  }

  function center(id) {
    const p = bench.querySelector(`[data-pin="${id}"]`);
    const b = bench.getBoundingClientRect();
    const r = p.getBoundingClientRect();
    return { x: r.left + r.width / 2 - b.left, y: r.top + r.height / 2 - b.top, side: p.classList[1] };
  }
  const push = { left: [-1, 0], right: [1, 0], top: [0, -1], bottom: [0, 1] };
  function redraw() {
    svg.setAttribute("width", bench.clientWidth);
    svg.setAttribute("height", bench.clientHeight);
    for (const w of wires) {
      const a = center(w.from), b = center(w.to);
      const d = Math.max(40, Math.hypot(b.x - a.x, b.y - a.y) * 0.4);
      const [ax, ay] = push[a.side], [bx, by] = push[b.side];
      const path = `M${a.x},${a.y} C${a.x + ax * d},${a.y + ay * d} ${b.x + bx * d},${b.y + by * d} ${b.x},${b.y}`;
      w.base.setAttribute("d", path);
      w.flow.setAttribute("d", path);
    }
  }
  const ro = new ResizeObserver(() => redraw());
  ro.observe(bench);
  return { bench, comp, wire, redraw: () => requestAnimationFrame(redraw), destroy: () => ro.disconnect() };
}

function makeMonitor(root) {
  const body = el("div", { class: "monitor-body", role: "log", "aria-live": "polite" });
  const clear = el("button", { text: "pulisci", style: "font-size:11px;padding:1px 8px;background:transparent;color:inherit;border-color:rgba(255,255,255,0.2)", onclick: () => body.replaceChildren() });
  root.append(el("div", { class: "monitor" }, el("div", { class: "monitor-head" }, el("span", { text: "Monitor seriale" }), clear), body));
  return (t, msg, tone = "") => {
    body.append(el("div", {}, el("span", { class: "t", text: t == null ? "      " : `t=${String(t).padStart(4, " ")} ` }), el("span", { class: tone, text: msg })));
    body.scrollTop = body.scrollHeight;
  };
}

// Il clock: un colpo = un giro dell'anello. Comune a tutti i banchi con stato.
function clockComponent(B, x, y, { onTick, rate = 6, autostart = false, max = 20 }) {
  const S = { t: 0, running: false, timer: null, busy: false };
  const tEl = el("span", { class: "clock-t", text: "0" });
  const led = el("span", { class: "clock-led" });
  const runBtn = el("button", { class: "primary", text: "▶ Esegui" });
  const stepBtn = el("button", { text: "Step ▸|" });
  const speed = el("input", { type: "range", min: "1", max: String(max), value: String(rate), "aria-label": "Giri al secondo", style: "width:110px" });
  const hz = el("span", { class: "muted num", text: `${rate} giri/s` });
  speed.oninput = () => (hz.textContent = `${speed.value} giri/s`);
  B.comp({ x, y, w: 230, kind: "strumento", cls: "k-tool", title: "Clock dell'anello", pins: [{ id: "clock.tick", side: "right", at: 0.5, label: "tick" }] },
    el("div", { class: "col" },
      el("div", { class: "row" }, led, el("span", { class: "muted", text: "giro t =" }), tEl),
      el("div", { class: "row" }, stepBtn, runBtn),
      el("div", { class: "row" }, speed, hz),
      el("div", { class: "muted", text: "Tasti: → un giro, spazio esegui/pausa" })));
  async function tick() {
    if (S.busy) return true;
    S.busy = true;
    led.classList.add("on");
    let goOn = true;
    try { goOn = (await onTick(S.t + 1)) !== false; S.t += 1; tEl.textContent = String(S.t); }
    catch (e) { goOn = false; }
    setTimeout(() => led.classList.remove("on"), 80);
    S.busy = false;
    return goOn;
  }
  function loop() {
    if (!S.running) return;
    tick().then((goOn) => {
      if (!goOn) return api_.stop();
      S.timer = setTimeout(loop, 1000 / Number(speed.value));
    });
  }
  const api_ = {
    start() { if (S.running) return; S.running = true; runBtn.textContent = "⏸ Pausa"; api_.onRun?.(true); loop(); },
    stop() { S.running = false; clearTimeout(S.timer); runBtn.textContent = "▶ Esegui"; api_.onRun?.(false); },
    toggle() { S.running ? api_.stop() : api_.start(); },
    step: tick,
    reset() { S.t = 0; tEl.textContent = "0"; },
    speed,
    get t() { return S.t; },
    get running() { return S.running; },
  };
  runBtn.onclick = () => api_.toggle();
  stepBtn.onclick = () => tick();
  if (autostart) setTimeout(() => api_.start(), 300);
  return api_;
}

// Il blocco "rete chiusa": mostra le regioni dello strato di taglio con il loro ruolo TCA.
function netComponent(B, x, y, w, title, pins) {
  const regionsBox = el("div", { class: "regions" });
  const stat = el("div", { class: "netstat" });
  const extra = el("div", {});
  const ring = svgEl("svg", { width: 34, height: 22, viewBox: "0 0 34 22" });
  ring.append(svgEl("path", { d: "M6,11 a11,8 0 1,1 22,0 a11,8 0 1,1 -22,0", fill: "none", stroke: "var(--series-7)", "stroke-width": 2 }),
    svgEl("path", { d: "M26,6 l3,4 l-5,1 z", fill: "var(--series-7)" }));
  B.comp({ x, y, w, kind: "rete chiusa", cls: "k-net", title, pins },
    el("div", { class: "loop-ring" }, ring, el("span", { text: "lo strato di taglio torna in ingresso a ogni giro" })),
    regionsBox, stat, extra);
  return {
    setRegions(list) {
      // list: [{name, size, role: e|s|v|l, note}]
      const roleName = { e: "eco", s: "scritto", v: "memoria visibile", l: "memoria latente" };
      regionsBox.replaceChildren(...list.map((r) => el("div", { class: "region", title: r.note || "" },
        el("span", { class: "rname", text: r.name }), el("span", { class: "rsize", text: String(r.size) }),
        el("span", { class: `role ${r.role}`, text: r.value != null ? `${roleName[r.role]} · ${r.value}` : roleName[r.role] }))));
    },
    setStat(active, total, note) {
      stat.replaceChildren(el("span", {}, "nascosti attivi "), el("b", { text: String(active) }), el("span", { text: ` / ${total}` }), note ? el("span", { text: ` · ${note}` }) : null);
    },
    extra,
  };
}

function rulesComponent(B, x, y, w, pinId) {
  const list = el("ul", { class: "rules" });
  const head = el("div", { class: "muted", text: "Collega una sonda alla rete: qui compaiono le regole dei neuroni nascosti accesi nell'ultimo giro." });
  B.comp({ x, y, w, kind: "sonda", cls: "k-probe", title: "Analizzatore logico", pins: [{ id: pinId, side: "top", at: 0.5 }] }, head, list);
  return {
    show(rules, note) {
      head.textContent = note || "";
      list.replaceChildren(...rules.map((r) => typeof r === "string"
        ? el("li", {}, el("div", { class: "then", text: r }))
        : el("li", {}, el("div", { class: "if", text: `se ${r.if}` }), el("div", { class: "then", text: `→ ${r.then}` }))));
      if (!rules.length) list.append(el("li", {}, el("div", { class: "if", text: "nessuna regola oltre alla memoria che si autosostiene" })));
    },
  };
}

// ------------------------------------------------------------------ banco 06: memoria dei numeri
function benchNumbers(exp, root, ctx) {
  const B = makeBench(root, 690);
  const log = makeMonitor(root);
  const S = { state: null, n: 124, total: 0, levels: 10, lastDigit: null, history: 0 };

  // tastiera umana
  const keys = [...Array(10).keys()].map((d) => el("button", { text: String(d), "aria-label": `Invia la cifra ${d}`, onclick: () => send(d) }));
  const lastEl = el("span", { class: "num", text: "—" });
  B.comp({ x: 16, y: 16, w: 250, kind: "input umano", cls: "k-input", title: "Tastiera numerica", pins: [{ id: "kp.out", side: "right", at: 0.5, label: "cifra" }] },
    el("div", { class: "keypad" }, ...keys),
    el("div", { class: "row", style: "margin-top:8px" }, el("span", { class: "muted", text: "ultimo input:" }), lastEl),
    el("div", { class: "muted", style: "margin-top:4px", text: "Puoi anche digitare 0–9 sulla tastiera del computer." }));

  const clock = clockComponent(B, 16, 250, { onTick: tick, rate: 5, autostart: true });

  const net = netComponent(B, 330, 16, 300, "124 → 323 → 124", [
    { id: "net.in", side: "left", at: 0.25, label: "X, F" },
    { id: "net.tick", side: "left", at: 0.7, label: "tick" },
    { id: "net.out", side: "right", at: 0.3, label: "C, L" },
    { id: "net.mem", side: "bottom", at: 0.35, label: "" },
    { id: "net.probe", side: "bottom", at: 0.8, label: "" },
  ]);
  net.setRegions([
    { name: "X", size: 10, role: "s", note: "la cifra digitata" },
    { name: "F", size: 1, role: "s", note: "flag nuovo input" },
    { name: "M", size: 100, role: "l", note: "registro: cifra × quanti input fa" },
    { name: "C", size: 3, role: "v", note: "colore della luce" },
    { name: "L", size: 10, role: "v", note: "luminosità a termometro" },
  ]);

  // luce
  const ledBig = el("div", { class: "led-big" });
  const ledName = el("div", { class: "led-name" });
  const levels = el("div", { class: "levels", "aria-label": "Luminosità" }, ...Array.from({ length: 10 }, () => el("span")));
  B.comp({ x: 700, y: 16, w: 230, kind: "uscita", cls: "k-output", title: "Luce", pins: [{ id: "led.in", side: "left", at: 0.3, label: "C, L" }] },
    el("div", { class: "led-wrap" }, ledBig, ledName, levels,
      el("div", { class: "legend-colors" },
        el("span", {}, el("i", { style: "background:var(--red)" }), "rosso: tra gli ultimi 3 input"),
        el("span", {}, el("i", { style: "background:var(--yellow)" }), "giallo: tra gli ultimi 10"),
        el("span", {}, el("i", { style: "background:var(--green)" }), "verde: nuova o più vecchia di 10"))));

  // registro
  const regTable = el("table", { class: "reg", "aria-label": "Registro M" });
  B.comp({ x: 330, y: 330, w: 300, kind: "memoria latente", cls: "k-net", title: "Registro M (dentro la rete)", pins: [{ id: "reg.in", side: "top", at: 0.35 }] },
    el("div", { class: "muted", style: "margin-bottom:4px", text: "riga = cifra · colonna = quanti input fa" }), regTable);

  const rules = rulesComponent(B, 700, 340, 500, "rules.in");

  const wKp = B.wire("kp.out", "net.in", "data");
  const wClk = B.wire("clock.tick", "net.tick", "clock");
  const wOut = B.wire("net.out", "led.in", "out");
  B.wire("net.mem", "reg.in", "probe");
  B.wire("net.probe", "rules.in", "probe");
  clock.onRun = (on) => wClk.set(on);
  B.redraw();

  function drawRegister(M, current) {
    const head = el("tr", {}, el("th", {}), ...Array.from({ length: 10 }, (_, k) => el("th", { class: k < 3 ? "z1" : "z2", text: String(k + 1) })));
    const rows = M.map((row, v) => el("tr", { class: v === current ? "cur" : "" }, el("th", { text: String(v) }),
      ...row.map((b, k) => el("td", { class: `${b ? "on" : ""} ${k < 3 ? "z1" : "z2"}`, title: b ? `${v} inserito ${k + 1} input fa` : "" }))));
    regTable.replaceChildren(el("thead", {}, head), el("tbody", {}, ...rows));
  }
  function drawLight(d) {
    const css = { rosso: "var(--red)", giallo: "var(--yellow)", verde: "var(--green)" }[d.color];
    const a = d.level / S.levels;
    if (css && a > 0) {
      ledBig.style.background = `color-mix(in srgb, ${css} ${Math.round(25 + 75 * a)}%, var(--led-off))`;
      ledBig.style.boxShadow = `0 0 ${Math.round(40 * a)}px ${Math.round(10 * a)}px color-mix(in srgb, ${css} ${Math.round(70 * a)}%, transparent)`;
      ledName.textContent = `${d.color} · ${d.level}/${S.levels}`;
    } else {
      ledBig.style.background = "var(--led-off)";
      ledBig.style.boxShadow = "none";
      ledName.textContent = "spenta";
    }
    [...levels.children].forEach((s, i) => (s.style.background = i < d.level && css ? css : "var(--led-off)"));
  }

  async function send(d) {
    if (!S.state) return;
    keys.forEach((k, i) => k.classList.toggle("hit", i === d));
    setTimeout(() => keys[d].classList.remove("hit"), 250);
    const r = await api("/api/exp06/input", { state: S.state, digit: d });
    S.state = r.state; S.lastDigit = d; S.history += 1;
    lastEl.textContent = String(d);
    wKp.pulse();
    log(clock.t, `input #${S.history}: cifra ${d} → l'input sovrascrive X e F (11 neuroni su 124)`, "i");
    if (!clock.running) log(null, "il clock è fermo: premi Step o Esegui per far girare l'anello");
  }

  async function tick(t) {
    const hadInput = S.lastDigit != null && S.pending !== false && new Float32Array(S.state)[10] > 0.5;
    const r = await api("/api/exp06/step", { state: S.state });
    S.state = r.state;
    const d = r.decoded;
    drawLight(d);
    drawRegister(d.M, S.lastDigit);
    net.setStat(r.hidden_active, r.hidden_total, `${r.holds} tengono fermo il registro`);
    rules.show(r.fired, r.fired.length ? "regole accese in questo giro:" : "");
    if (hadInput) {
      const why = r.fired.find((x) => x.includes("→")) || "";
      const tone = { rosso: "r", giallo: "w", verde: "g" }[d.color];
      log(t, `la rete risponde ${d.color.toUpperCase()}: ${why}`, tone);
      wOut.pulse(800);
    } else if (d.level === 0 && S.wasOn) {
      log(t, "la luce si è spenta: racconto finito, il registro resta (memoria)");
    }
    if (d.level > 0) wOut.pulse(300);
    S.wasOn = d.level > 0;
    return true;
  }

  const onKey = (ev) => {
    if (ev.target.closest("input, select")) return;
    if (/^[0-9]$/.test(ev.key)) { send(Number(ev.key)); }
    else if (ev.key === " ") { ev.preventDefault(); clock.toggle(); }
    else if (ev.key === "ArrowRight") { ev.preventDefault(); clock.step(); }
  };
  document.addEventListener("keydown", onKey);
  ctx.cleanup.push(() => { clock.stop(); document.removeEventListener("keydown", onKey); B.destroy(); });

  api("/api/exp06/new").then((r) => {
    S.state = r.state; S.levels = r.levels;
    drawLight(r.decoded); drawRegister(r.decoded.M, null);
    net.setStat(0, r.n_hidden);
    rules.show([], "");
    log(null, "Banco pronto. Il clock gira da solo: digita cifre e guarda la luce e il registro.", "i");
    log(null, "Prova: 3, 7, 3 (rosso) · poi 1 5 9 2 8 0 4 e di nuovo 7 (giallo).");
  });
}

// ------------------------------------------------------------------ banco 07: sinusoide e clock
function benchSine(exp, root, ctx) {
  const B = makeBench(root, 760);
  const log = makeMonitor(root);
  const WINDOW = 3; // secondi mostrati dall'oscilloscopio
  const S = { phase: null, naive: null, reflex: null, last: null, t: 0, pts: [], f: 2, design: 20, tMax: 30 };

  const clock = clockComponent(B, 16, 16, { onTick: tick, rate: 12, autostart: true, max: 60 });

  const dtEl = el("div", { class: "clock-t", text: "— ms" });
  const tEl = el("div", { class: "muted num" });
  B.comp({ x: 16, y: 260, w: 230, kind: "input", cls: "k-input", title: "Cronometro",
    pins: [{ id: "chrono.in", side: "top", at: 0.5 }, { id: "chrono.dt", side: "right", at: 0.35, label: "DT" }, { id: "chrono.t", side: "right", at: 0.75, label: "T" }] },
    el("div", { class: "muted", text: "misura il tempo reale: scrive DT (dall'ultimo giro) e T (dall'accensione) a ogni giro" }),
    dtEl, tEl, el("button", { text: "Azzera il tempo", style: "margin-top:6px", onclick: () => reset() }));

  const netT = netComponent(B, 320, 16, 300, "con memoria · 3 → 326 → 3", [
    { id: "nt.dt", side: "left", at: 0.4, label: "DT" }, { id: "nt.out", side: "right", at: 0.5, label: "SIN" }]);
  const netR = netComponent(B, 320, 270, 300, "senza memoria · 2 → 3900 → 2", [
    { id: "nr.t", side: "left", at: 0.4, label: "T" }, { id: "nr.out", side: "right", at: 0.5, label: "SIN" }]);
  const netN = netComponent(B, 320, 520, 300, "ingenua · 2 → 2", [
    { id: "nn.tick", side: "left", at: 0.4, label: "tick" }, { id: "nn.out", side: "right", at: 0.5, label: "Y" }]);
  netN.setRegions([
    { name: "X", size: 1, role: "l", note: "seconda coordinata della rotazione" },
    { name: "Y", size: 1, role: "v", note: "uscita letta" }]);
  netN.extra.append(el("div", { class: "muted", style: "margin-top:6px", text: "ruota di 36° a ogni giro: tarata per 20 giri/s, non sa quanto tempo passa" }));
  const horizon = el("div", { class: "muted", style: "margin-top:6px" });
  netR.extra.append(horizon);

  const scopeSvg = svgEl("svg", { viewBox: "0 0 1000 420", role: "img", "aria-label": "Oscilloscopio in tempo reale" });
  const readout = el("div", { class: "facts" });
  const legendBox = el("div", { class: "legend" });
  [["con memoria", "var(--series-1)", "none", 3], ["senza memoria", "var(--series-4)", "10 6", 3], ["ingenua", "var(--series-2)", "none", 3], ["ideale sin(2π·2·t)", "var(--text-secondary)", "none", 1.5]]
    .forEach(([n, c, d, w]) => { const k = svgEl("svg", { width: 22, height: 10 }); k.append(svgEl("line", { x1: 1, y1: 5, x2: 21, y2: 5, stroke: c, "stroke-width": w + 0.5, "stroke-dasharray": d })); legendBox.append(el("span", { class: "key" }, k, el("span", { text: n }))); });
  B.comp({ x: 690, y: 16, w: 510, kind: "strumento", cls: "k-tool", title: "Oscilloscopio in tempo reale",
    pins: [{ id: "sc.a", side: "left", at: 0.25 }, { id: "sc.r", side: "left", at: 0.5 }, { id: "sc.b", side: "left", at: 0.75 }] },
    readout, legendBox, el("div", { class: "chart" }, scopeSvg));

  B.wire("clock.tick", "chrono.in", "clock");
  const wDt = B.wire("chrono.dt", "nt.dt", "data");
  const wT = B.wire("chrono.t", "nr.t", "data");
  const wClkN = B.wire("clock.tick", "nn.tick", "clock");
  const outs = [B.wire("nt.out", "sc.a", "out"), B.wire("nr.out", "sc.r", "out"), B.wire("nn.out", "sc.b", "out")];
  clock.onRun = (on) => { wClkN.set(on); wDt.set(on); wT.set(on); outs.forEach((w) => w.set(on)); if (!on) S.prev = null; };

  function drawNets(r) {
    netT.setRegions([
      { name: "DT", size: 1, role: "s", note: "tempo dall'ultimo giro, riscritto a ogni giro", value: r ? `${(1000 * r.dt_used).toFixed(0)} ms` : null },
      { name: "φ", size: 1, role: "l", note: "fase accumulata: la memoria che integra il tempo", value: r ? r.phi.toFixed(3) : null },
      { name: "SIN", size: 1, role: "v", note: "uscita letta (non rientra nel calcolo)", value: r ? r.sin.toFixed(3) : null }]);
    netR.setRegions([
      { name: "T", size: 1, role: "s", note: "tempo assoluto, riscritto a ogni giro", value: r ? `${S.t.toFixed(2)} s` : null },
      { name: "SIN", size: 1, role: "v", note: "uscita letta (non rientra nel calcolo)", value: r ? r.y_reflex.toFixed(3) : null }]);
    const left = S.tMax - S.t;
    horizon.textContent = left > 0 ? `orizzonte: copre ${S.tMax} s, restano ${left.toFixed(1)} s` : `oltre l'orizzonte di ${S.tMax} s: la rete tace. Azzera il tempo per ricominciare.`;
  }

  function freqOf(key) {
    const p = S.pts.filter((q) => q.t > S.t - 2 * WINDOW);
    const ups = [];
    for (let i = 1; i < p.length; i++) if (p[i - 1][key] < 0 && p[i][key] >= 0) {
      const a = p[i - 1], b = p[i];
      ups.push(a.t + (-a[key]) * (b.t - a.t) / (b[key] - a[key]));
    }
    return ups.length >= 2 ? (ups.length - 1) / (ups[ups.length - 1] - ups[0]) : null;
  }

  function drawScope() {
    const W = 1000, H = 420, m = { l: 56, r: 12, t: 14, b: 34 };
    const t1 = Math.max(S.t, WINDOW), t0 = t1 - WINDOW;
    const x = (t) => m.l + ((t - t0) / WINDOW) * (W - m.l - m.r);
    const y = (v) => m.t + ((1 - v) / 2) * (H - m.t - m.b);
    scopeSvg.replaceChildren();
    const ax = svgEl("g", { class: "axis" });
    for (const v of [-1, 0, 1]) {
      ax.append(svgEl("line", { class: "gridline", x1: m.l, x2: W - m.r, y1: y(v), y2: y(v) }));
      const tx = svgEl("text", { x: m.l - 8, y: y(v) + 6, "text-anchor": "end" }); tx.textContent = String(v); ax.append(tx);
    }
    for (let s = Math.ceil(t0 * 2) / 2; s <= t1; s += 0.5) {
      ax.append(svgEl("line", { class: "gridline", x1: x(s), x2: x(s), y1: m.t, y2: H - m.b }));
      const tx = svgEl("text", { x: x(s), y: H - 8, "text-anchor": "middle" }); tx.textContent = `${s.toFixed(1)} s`; ax.append(tx);
    }
    scopeSvg.append(ax);
    const ideal = [];
    for (let i = 0; i <= 300; i++) { const t = t0 + (i / 300) * WINDOW; ideal.push(`${i ? "L" : "M"}${x(t).toFixed(1)},${y(Math.sin(2 * Math.PI * S.f * t)).toFixed(1)}`); }
    scopeSvg.append(svgEl("path", { d: ideal.join(""), fill: "none", stroke: "var(--text-secondary)", "stroke-width": 1.5, opacity: 0.8 }));
    const vis = S.pts.filter((p) => p.t >= t0);
    for (const [key, color, dash] of [["n", "var(--series-2)", "none"], ["s", "var(--series-1)", "none"], ["r", "var(--series-4)", "10 6"]]) {
      if (!vis.length) continue;
      scopeSvg.append(svgEl("path", { d: vis.map((p, i) => `${i ? "L" : "M"}${x(p.t).toFixed(1)},${y(p[key]).toFixed(1)}`).join(""), fill: "none", stroke: color, "stroke-width": 3, "stroke-linejoin": "round", "stroke-dasharray": dash }));
      if (vis.length < 120) for (const p of vis) scopeSvg.append(svgEl("circle", { cx: x(p.t), cy: y(p[key]), r: key === "r" ? 4 : 6, fill: color, stroke: "var(--surface-1)", "stroke-width": 2 }));
    }
    const rate = S.last ? 1 / S.last : 0;
    const f = (v) => (v ? `${v.toFixed(2)} Hz` : "—");
    readout.replaceChildren(
      ...[["clock reale", rate ? `${rate.toFixed(1)} giri/s` : "—"], ["campioni per ciclo", rate ? (rate / S.f).toFixed(1) : "—"],
        ["con memoria", f(freqOf("s"))], ["senza memoria", f(freqOf("r"))], ["ingenua", f(freqOf("n"))]]
        .map(([k, v]) => el("div", { class: "fact" }, el("div", { class: "v", text: v }), el("div", { class: "k", text: k }))));
  }

  async function tick() {
    const now = performance.now() / 1000;
    const dt = S.prev == null ? 1 / Number(clock.speed.value) : now - S.prev;
    S.prev = now;
    const r = await api("/api/exp07/step", { phase: S.phase, naive: S.naive, reflex: S.reflex, dt, t: S.t + Math.min(dt, 2) });
    const wasInside = S.t < S.tMax;
    S.phase = r.phase; S.naive = r.naive; S.reflex = r.reflex; S.t += r.dt_used; S.last = r.dt_used;
    S.pts.push({ t: S.t, s: r.sin, n: r.y_naive, r: r.y_reflex });
    while (S.pts.length && S.pts[0].t < S.t - 2 * WINDOW) S.pts.shift();
    dtEl.textContent = `DT ${(1000 * r.dt_used).toFixed(0)} ms`;
    tEl.textContent = `T ${S.t.toFixed(2)} s · clock ${(1 / r.dt_used).toFixed(1)} giri/s`;
    drawNets(r);
    netT.setStat(r.hidden_active, r.hidden_total, "la fase φ porta il passato");
    netR.setStat(r.reflex_active, r.reflex_total, "ogni giro riparte da zero");
    drawScope();
    if (wasInside && S.t >= S.tMax) log(null, `T = ${S.tMax} s: la rete senza memoria ha finito i suoi neuroni e tace. Quella con memoria continua.`, "r");
    const rr = Math.round(1 / r.dt_used);
    const band = rr < 4 ? "sotto" : rr < 8 ? "vicino" : "sopra";
    if (band !== S.band) {
      S.band = band;
      if (band === "sotto") log(null, `clock ~${rr} giri/s: sotto il limite di Nyquist (4 giri/s). I campioni sono giusti ma l'onda che vedi è un alias.`, "r");
      else if (band === "vicino") log(null, `clock ~${rr} giri/s: pochi campioni per ciclo, curva grezza ma ancora a 2 Hz.`, "w");
      else log(null, `clock ~${rr} giri/s: curva fine. Con e senza memoria restano a 2 Hz, l'ingenua va a ${(2 * rr / S.design).toFixed(1)} Hz.`, "g");
    }
    return true;
  }

  async function reset() {
    const r = await api("/api/exp07/new");
    S.phase = r.phase; S.naive = r.naive; S.reflex = r.reflex; S.f = r.f; S.design = r.design_rate; S.tMax = r.t_max;
    S.t = 0; S.pts = []; S.prev = null;
    netT.setStat(0, r.n_hidden); netR.setStat(0, r.n_hidden_reflex);
    drawNets(null); drawScope();
    log(null, "Tempo azzerato: le tre reti ripartono da t = 0.", "i");
  }

  const onKey = (ev) => {
    if (ev.target.closest("input, select")) return;
    if (ev.key === " ") { ev.preventDefault(); clock.toggle(); }
    else if (ev.key === "ArrowRight") { ev.preventDefault(); clock.step(); }
  };
  document.addEventListener("keydown", onKey);
  ctx.cleanup.push(() => { clock.stop(); document.removeEventListener("keydown", onKey); B.destroy(); });

  reset().then(() => {
    log(null, "Con memoria: integra DT nella fase. Senza memoria: calcola il seno dal solo T, ma copre solo 30 s.");
    log(null, "La memoria non sparisce: senza memoria la deve fare il cronometro, che somma i DT per dare T.");
  });
}

// ------------------------------------------------------------------ banchi 04-05: labirinto
const MASK_REGIONS = [
  ["M", 64, "foto del labirinto"], ["K", 64, "dov'è la chiave"], ["P", 64, "posizione"], ["D", 4, "dove guarda"],
  ["R", 4, "passo fatto (letto)"], ["STOP", 1, "fine racconto"], ["CHIAVE", 1, "chiave in tasca"], ["VOCE", 1, "narratore (letto)"],
];
const PRESETS = {
  C0: ["M", "K", "P", "D", "R", "STOP", "CHIAVE", "VOCE"],
  C1: ["M", "K", "P", "D", "R", "STOP", "VOCE"],
  C2: ["M", "K"],
};
const READ = new Set(["R", "VOCE"]);

function benchMaze(exp, root, ctx) {
  const withKey = !!exp.withKey;
  const B = makeBench(root, withKey ? 760 : 650);
  const log = makeMonitor(root);
  const api0 = withKey ? "/api/exp05" : "/api/exp04";
  const S = { input: null, state: null, decoded: null, trail: new Map(), tape: [], mask: new Set(PRESETS.C1), key: true, episodes: 0 };

  // generatore di labirinti
  const preview = el("div", { class: "board small", "aria-label": "Anteprima del labirinto" });
  const keySeg = withKey ? el("div", { class: "seg", role: "group", "aria-label": "Chiave nel labirinto" },
    el("button", { "aria-pressed": "true", text: "con chiave", onclick: (e) => setKey(true, e) }),
    el("button", { "aria-pressed": "false", text: "senza chiave", onclick: (e) => setKey(false, e) })) : null;
  B.comp({ x: 16, y: 16, w: 250, kind: "input", cls: "k-input", title: "Generatore di labirinti", pins: [withKey ? { id: "gen.out", side: "bottom", at: 0.5, label: "foto 8×8" } : { id: "gen.out", side: "right", at: 0.5, label: "foto 8×8" }] },
    el("div", { class: "col" },
      keySeg,
      el("button", { class: "primary", text: "Genera e invia", onclick: () => sendInput() }),
      preview,
      el("div", { class: "muted", text: "Pixel neri = muro. Ingresso in alto a sinistra, uscita in basso a destra." })));

  // maschera di scrittura (solo 05)
  let maskBox = null, maskNote = null;
  if (withKey) {
    maskBox = el("div", { class: "mask" });
    maskNote = el("div", { class: "muted", style: "margin-top:6px" });
    B.comp({ x: 16, y: 330, w: 250, kind: "input", cls: "k-input", title: "Maschera di scrittura",
      pins: [{ id: "mask.in", side: "top", at: 0.5 }, { id: "mask.out", side: "right", at: 0.5, label: "scrive" }] },
      el("div", { class: "row", style: "margin-bottom:6px" }, el("span", { class: "muted", text: "preset:" }),
        ...Object.keys(PRESETS).map((p) => el("button", { text: p, onclick: () => { S.mask = new Set(PRESETS[p]); drawMask(); } }))),
      maskBox, maskNote);
  }

  const clock = clockComponent(B, 16, withKey ? 590 : 330, { onTick: tick, rate: 8 });

  const net = netComponent(B, 320, 16, 290, withKey ? "203 → 1094 → 203" : "138 → 957 → 138", [
    { id: "net.in", side: "left", at: 0.2, label: "input" },
    { id: "net.tick", side: "left", at: 0.75, label: "tick" },
    { id: "net.out", side: "right", at: 0.2, label: "P, D" },
    { id: "net.r", side: "right", at: 0.75, label: "R" },
    { id: "net.probe", side: "bottom", at: 0.5, label: "" },
  ]);

  // display del labirinto
  const board = el("div", { class: "board", role: "grid", "aria-label": "Labirinto" });
  const status = el("div", { class: "status" });
  B.comp({ x: 680, y: 16, w: 370, kind: "uscita", cls: "k-output", title: "Display del labirinto", pins: [{ id: "disp.in", side: "left", at: 0.2, label: "P, D" }] },
    board, status);

  const tape = el("div", { class: "tape" });
  B.comp({ x: 680, y: withKey ? 500 : 480, w: 520, kind: "uscita", cls: "k-output", title: "Nastro del racconto · neuroni R", pins: [{ id: "tape.in", side: "left", at: 0.5, label: "R" }] }, tape);

  const rules = rulesComponent(B, 320, withKey ? 470 : 400, 320, "rules.in");

  const wGen = withKey ? B.wire("gen.out", "mask.in", "data") : B.wire("gen.out", "net.in", "data");
  const wMask = withKey ? B.wire("mask.out", "net.in", "data") : null;
  const wClk = B.wire("clock.tick", "net.tick", "clock");
  const wOut = B.wire("net.out", "disp.in", "out");
  const wR = B.wire("net.r", "tape.in", "out");
  B.wire("net.probe", "rules.in", "probe");
  clock.onRun = (on) => wClk.set(on);

  function setKey(v, ev) {
    S.key = v;
    [...ev.target.parentElement.children].forEach((b) => b.setAttribute("aria-pressed", String(b === ev.target)));
  }

  function maskWritten() { return MASK_REGIONS.filter(([n]) => S.mask.has(n)); }
  function drawMask() {
    maskBox.replaceChildren(...MASK_REGIONS.map(([n, size, hint]) => {
      const on = S.mask.has(n);
      return el("button", { class: "sw", "aria-pressed": String(on), title: hint, onclick: () => { on ? S.mask.delete(n) : S.mask.add(n); drawMask(); } },
        el("span", { text: n }), el("span", { class: "st", text: on ? "scrive" : "memoria" }));
    }));
    const written = maskWritten().reduce((a, [, s]) => a + s, 0);
    maskNote.textContent = `Il prossimo input scrive ${written} neuroni su 203: memoria ${(100 * (203 - written) / 203).toFixed(1)}%. Il primo input scrive sempre tutto.`;
    const IO = [...S.mask].filter((n) => READ.has(n)).reduce((a, n) => a + MASK_REGIONS.find((r) => r[0] === n)[1], 0);
    renderClass(exp, { cut: "stato", n: 203, I: written, O: 5, IO, label: "maschera del prossimo input" });
  }

  function drawNet() {
    const n = withKey ? MASK_REGIONS : MASK_REGIONS.filter(([nm]) => nm !== "K" && nm !== "CHIAVE");
    const written = S.input ? new Set(S.input.written || n.map(([nm]) => nm)) : new Set(n.map(([nm]) => nm));
    const d = S.decoded || {};
    const val = { P: d.pos ? `(${d.pos[0]},${d.pos[1]})` : null, D: d.D, R: d.R || "—", STOP: d.STOP ? "acceso" : "spento", CHIAVE: d.CHIAVE ? "in tasca" : "no", VOCE: d.VOCE != null ? String(Math.round(d.VOCE)) : null };
    net.setRegions(n.map(([nm, size, hint]) => {
      const w = written.has(nm), r = READ.has(nm);
      return { name: nm, size, note: hint, role: w && r ? "e" : w ? "s" : r ? "v" : "l", value: val[nm] };
    }));
  }

  function drawBoard(target, cellsClass) {
    const inp = S.input;
    target.replaceChildren();
    if (!inp) return;
    const pos = S.decoded?.pos;
    for (let r = 0; r < 8; r++) for (let c = 0; c < 8; c++) {
      const wall = inp.maze[r][c] === 1, k = `${r},${c}`;
      const cell = el("div", { class: "cell" + (wall ? " wall" : S.trail.has(k) && cellsClass !== "small" ? " trail" : ""), role: "gridcell" });
      if (cellsClass !== "small") {
        if (r === inp.exit[0] && c === inp.exit[1]) cell.append(el("span", { class: "tag", text: "U" }));
        if (r === inp.entry[0] && c === inp.entry[1]) cell.append(el("span", { class: "tag", text: "in" }));
        if (inp.key && r === inp.key[0] && c === inp.key[1]) cell.append(el("span", { class: "key" + (S.decoded.CHIAVE ? " taken" : ""), text: "🔑" }));
        if (pos && r === pos[0] && c === pos[1]) cell.append(el("div", { class: "here", text: ARROW[S.decoded.D] || "•" }));
        else if (S.trail.has(k)) cell.append(el("span", { text: ARROW[S.trail.get(k)] }));
      } else if (inp.key && r === inp.key[0] && c === inp.key[1]) cell.append(el("span", { text: "🔑" }));
      target.append(cell);
    }
  }
  function drawTape() {
    tape.replaceChildren(...S.tape.map((it, i) => it.brk ? el("span", { class: "brk", text: it.brk })
      : el("span", { class: "a" + (i === S.tape.length - 1 ? " last" : ""), text: ARROW[it.d], title: `t = ${it.t}` })));
    tape.scrollTop = tape.scrollHeight;
  }
  function drawStatus() {
    const d = S.decoded;
    if (!d) return (status.textContent = "");
    if (d.STOP) status.textContent = "STOP · racconto finito: la rete tace, lo stato non cambia più.";
    else if (withKey && !d.CHIAVE) status.textContent = "Senza chiave l'uscita non si apre.";
    else status.textContent = "";
  }
  function drawAll() { drawBoard(board); drawBoard(preview, "small"); drawNet(); drawTape(); drawStatus(); B.redraw(); }

  async function sendInput() {
    clock.stop();
    const body = withKey ? { key: S.key, state: S.state, regions: [...S.mask] } : {};
    const r = await api(withKey ? `${api0}/input` : `${api0}/new`, body);
    const first = !S.state;
    S.input = r; S.state = r.state; S.decoded = r.decoded; S.trail = new Map(); S.episodes += 1;
    clock.reset();
    wGen.pulse(700); wMask?.pulse(700);
    const keyTxt = withKey ? (r.key ? " con chiave" : " senza chiave") : "";
    S.tape.push({ brk: `input ${S.episodes}` });
    if (withKey) {
      const mem = r.written.length === MASK_REGIONS.length ? "nessuna memoria" : `memoria ${r.memory_pct}%: restano ${MASK_REGIONS.map(([n]) => n).filter((n) => !r.written.includes(n)).join(", ")}`;
      log(null, `input ${S.episodes}: labirinto${keyTxt} · scrive ${first ? "tutto (primo input)" : r.written.join(", ")} · ${mem}`, "i");
      if (!first) log(null, `   la rete parte con CHIAVE = ${r.decoded.CHIAVE ? "in tasca" : "no"}, STOP = ${r.decoded.STOP ? "acceso" : "spento"}`);
    } else {
      log(null, `input ${S.episodes}: nuovo labirinto · l'input scrive tutti i 138 neuroni`, "i");
    }
    drawAll();
    rules.show([], "Premi Step o Esegui sul clock.");
  }

  async function tick(t) {
    if (!S.state) return false;
    const prev = S.decoded.pos;
    const r = await api(`${api0}/step`, { state: S.state });
    const wasKey = S.decoded.CHIAVE;
    S.state = r.state; S.decoded = r.decoded;
    net.setStat(r.hidden_active, r.hidden_total, `${r.copies_active} ricopiano la foto`);
    rules.show(r.fired);
    if (r.decoded.R) {
      if (prev) S.trail.set(`${prev[0]},${prev[1]}`, r.decoded.R);
      S.tape.push({ d: r.decoded.R, t });
      wOut.pulse(300); wR.pulse(300);
    }
    if (withKey && !wasKey && r.decoded.CHIAVE) log(t, "chiave raccolta: il neurone CHIAVE si accende e si autosostiene", "w");
    drawAll();
    if (r.decoded.STOP) { log(t, `STOP: uscito dopo ${t - 1} passi. Il racconto è troncato qui.`, "g"); return false; }
    if (t >= 300) { log(t, "troncato a forza dopo 300 giri: la rete non trova l'uscita", "r"); return false; }
    return true;
  }

  const onKey = (ev) => {
    if (ev.target.closest("input, select")) return;
    if (ev.key === " ") { ev.preventDefault(); clock.toggle(); }
    else if (ev.key === "ArrowRight") { ev.preventDefault(); clock.step(); }
  };
  document.addEventListener("keydown", onKey);
  ctx.cleanup.push(() => { clock.stop(); document.removeEventListener("keydown", onKey); B.destroy(); });

  if (withKey) {
    drawMask();
    log(null, "Guida: 1) 'con chiave' → Genera e invia → Esegui: la rete prende la chiave ed esce.", "i");
    log(null, "       2) 'senza chiave', scegli nella maschera cosa scrive l'input → Genera e invia → Esegui.");
    log(null, "       C0 scrive tutto: la chiave è dimenticata. C1 lascia CHIAVE: la rete ricorda ed esce.");
    log(null, "       C2 lascia anche posizione e STOP: la rete crede di aver già finito.");
  }
  sendInput();
}

// ------------------------------------------------------------------ banchi 01-03: curve
const CURVE_SETUP = {
  "01": { api: "/api/exp01", dashed: [false, false, true],
    nets: [{ title: "2-3-2 · chiusura diretta", closure: "direct" }, { title: "2-3-2 · chiusura incrociata", closure: "crossed", note: "stessi pesi, poi pesi B" }] },
  "02": { api: "/api/exp02", dashed: [false, false],
    nets: [{ title: "2-3-2 · diretta", closure: "direct" }, { title: "2-3-2 · incrociata, pesi cercati", closure: "crossed" }] },
  "03": { api: "/api/exp03", dashed: [false, true],
    nets: [{ title: "anello tagliato su O · 2-3-2", closure: "direct", layers: [2, 3, 2] }, { title: "anello tagliato su H · 3-2-3", closure: "direct", layers: [3, 2, 3] }] },
};

function schematic(layers = [2, 3, 2], closure = "direct") {
  const W = 230, H = 150, xs = [40, 115, 190];
  const ys = (n) => Array.from({ length: n }, (_, i) => 62 + (i - (n - 1) / 2) * 34);
  const svg = svgEl("svg", { width: W, height: H, viewBox: `0 0 ${W} ${H}`, role: "img", "aria-label": `rete ${layers.join("-")} chiusura ${closure === "direct" ? "diretta" : "incrociata"}` });
  const pos = layers.map((n, l) => ys(n).map((y) => [xs[l], y]));
  for (let l = 0; l < 2; l++) for (const a of pos[l]) for (const b of pos[l + 1]) svg.append(svgEl("line", { class: "edge", x1: a[0], y1: a[1], x2: b[0], y2: b[1] }));
  // fili di chiusura: dall'uscita all'ingresso, passando sotto
  const outs = pos[2], ins = pos[0];
  outs.forEach((o, i) => {
    const j = closure === "crossed" && outs.length === 2 ? 1 - i : i;
    const t = ins[j];
    const yb = H - 8 - i * 9;
    svg.append(svgEl("path", { class: "loop", stroke: i ? "var(--series-2)" : "var(--series-1)", d: `M${o[0] + 12},${o[1]} C${W - 4},${o[1]} ${W - 4},${yb} ${o[0]},${yb} L${t[0]},${yb} C${6},${yb} ${6},${t[1]} ${t[0] - 12},${t[1]}` }));
  });
  const names = layers[0] === 3 ? [["H1", "H2", "H3"], ["O1", "O2"], ["H1", "H2", "H3"]] : [["I1", "I2"], ["H1", "H2", "H3"], ["O1", "O2"]];
  const cls = ["in", "hid", "out"];
  pos.forEach((col, l) => col.forEach(([x, y], i) => {
    svg.append(svgEl("circle", { class: `nrn ${cls[l]}`, cx: x, cy: y, r: 12 }));
    const t = svgEl("text", { x, y }); t.textContent = names[l][i]; svg.append(t);
  }));
  return el("div", { class: "schem" }, svg);
}

function benchCurves(exp, root, ctx) {
  const cfg = CURVE_SETUP[exp.id];
  const B = makeBench(root, 660);
  const log = makeMonitor(root);
  const genBtn = el("button", { class: "primary", text: "Nuova rete casuale" });
  const tableBtn = el("button", { text: "Tabella" });
  B.comp({ x: 16, y: 16, w: 220, kind: "input", cls: "k-input", title: "Generatore di pesi", pins: [{ id: "gen.a", side: "right", at: 0.35 }, { id: "gen.b", side: "right", at: 0.75 }] },
    el("div", { class: "col" }, genBtn, el("div", { class: "muted", text: "Estrae pesi casuali e un input iniziale; le reti girano 60 volte e l'oscilloscopio registra." })));
  cfg.nets.forEach((n, i) => {
    B.comp({ x: 290, y: 16 + i * 290, w: 260, kind: "rete chiusa", cls: "k-net", title: n.title,
      pins: [{ id: `n${i}.in`, side: "left", at: 0.5 }, { id: `n${i}.out`, side: "right", at: 0.5 }] },
      schematic(n.layers, n.closure), n.note ? el("div", { class: "muted", text: n.note }) : null);
  });
  const scopeBody = el("div", {});
  B.comp({ x: 610, y: 16, w: 590, kind: "strumento", cls: "k-tool", title: "Oscilloscopio",
    pins: [{ id: "scope.a", side: "left", at: 0.3 }, { id: "scope.b", side: "left", at: 0.7 }] }, el("div", { class: "row", style: "margin-bottom:6px" }, tableBtn), scopeBody);
  const wires = [B.wire("gen.a", "n0.in", "data"), B.wire("gen.b", "n1.in", "data"), B.wire("n0.out", "scope.a", "out"), B.wire("n1.out", "scope.b", "out")];
  let last = null, showTable = false;

  function draw() {
    scopeBody.replaceChildren();
    if (!last) return;
    scopeBody.append(el("div", { class: "facts" }, ...last.facts.map(([k, v]) => el("div", { class: "fact" }, el("div", { class: "v", text: v }), el("div", { class: "k", text: k })))));
    scopeBody.append(legend(last.panels[0].series.map((s) => s.name), cfg.dashed));
    for (const p of last.panels) scopeBody.append(lineChart(p, cfg.dashed));
    if (showTable) scopeBody.append(dataTable(last.panels));
    B.redraw();
  }
  async function load() {
    genBtn.disabled = true;
    log(null, "nuova rete: la faccio girare…", "i");
    try {
      last = await api(cfg.api, {});
      wires.forEach((w) => w.pulse(900));
      log(null, last.facts.map(([k, v]) => `${k}: ${v}`).join(" · "), "g");
    } catch (e) { log(null, `errore: ${e.message}`, "r"); }
    genBtn.disabled = false;
    draw();
  }
  genBtn.onclick = load;
  tableBtn.onclick = () => { showTable = !showTable; draw(); };
  ctx.cleanup.push(() => B.destroy());
  B.redraw();
  load();
}

function legend(names, dashed) {
  return el("div", { class: "legend" }, ...names.map((n, i) => {
    const s = svgEl("svg", { width: 22, height: 10 });
    s.append(svgEl("line", { x1: 1, y1: 5, x2: 21, y2: 5, stroke: `var(--series-${i + 1})`, "stroke-width": 2.5, "stroke-dasharray": dashed[i] ? "5 3" : "none" }));
    return el("span", { class: "key" }, s, el("span", { text: n }));
  }));
}

function lineChart(panel, dashed) {
  const W = 1000, H = 210, m = { l: 56, r: 12, t: 12, b: 34 };
  const n = panel.series[0].values.length;
  const x = (i) => m.l + (i / Math.max(1, n - 1)) * (W - m.l - m.r);
  const y = (v) => m.t + ((1 - v) / 2) * (H - m.t - m.b);
  const svg = svgEl("svg", { viewBox: `0 0 ${W} ${H}`, role: "img", "aria-label": `${panel.title} nel tempo` });
  const ax = svgEl("g", { class: "axis" });
  for (const v of [-1, 0, 1]) {
    ax.append(svgEl("line", { class: "gridline", x1: m.l, x2: W - m.r, y1: y(v), y2: y(v) }));
    const t = svgEl("text", { x: m.l - 8, y: y(v) + 4, "text-anchor": "end" }); t.textContent = String(v); ax.append(t);
  }
  for (let i = 0; i < n; i += Math.ceil(n / 6)) { const t = svgEl("text", { x: x(i), y: H - 6, "text-anchor": "middle" }); t.textContent = String(i); ax.append(t); }
  svg.append(ax);
  panel.series.forEach((s, si) => svg.append(svgEl("path", {
    d: s.values.map((v, i) => `${i ? "L" : "M"}${x(i).toFixed(1)},${y(v).toFixed(1)}`).join(""),
    fill: "none", stroke: `var(--series-${si + 1})`, "stroke-width": 3, "stroke-linejoin": "round", "stroke-dasharray": dashed[si] ? "9 6" : "none" })));
  const xh = svgEl("line", { class: "xhair", y1: m.t, y2: H - m.b, visibility: "hidden" });
  const dots = panel.series.map((_, si) => svgEl("circle", { r: 6, fill: `var(--series-${si + 1})`, stroke: "var(--surface-1)", "stroke-width": 2, visibility: "hidden" }));
  const hit = svgEl("rect", { x: m.l, y: 0, width: W - m.l - m.r, height: H, fill: "transparent", style: "pointer-events:all" });
  svg.append(xh, ...dots, hit);
  const tip = $("#tooltip");
  hit.addEventListener("pointermove", (ev) => {
    const r = svg.getBoundingClientRect();
    const i = Math.max(0, Math.min(n - 1, Math.round((((ev.clientX - r.left) / r.width) * W - m.l) / (W - m.l - m.r) * (n - 1))));
    xh.setAttribute("x1", x(i)); xh.setAttribute("x2", x(i)); xh.setAttribute("visibility", "visible");
    tip.replaceChildren(el("div", { class: "tt-head", text: `${panel.title} · t = ${i}` }));
    panel.series.forEach((s, si) => {
      dots[si].setAttribute("cx", x(i)); dots[si].setAttribute("cy", y(s.values[i])); dots[si].setAttribute("visibility", "visible");
      const k = svgEl("svg", { width: 14, height: 8 });
      k.append(svgEl("line", { x1: 1, y1: 4, x2: 13, y2: 4, stroke: `var(--series-${si + 1})`, "stroke-width": 2.5, "stroke-dasharray": dashed[si] ? "4 2" : "none" }));
      tip.append(el("div", { class: "tt-row" }, k, el("b", { text: s.values[i].toFixed(4) }), el("span", { text: s.name })));
    });
    tip.hidden = false;
    const tw = tip.offsetWidth;
    tip.style.left = `${ev.clientX + 16 + tw > innerWidth ? ev.clientX - tw - 16 : ev.clientX + 16}px`;
    tip.style.top = `${ev.clientY + 12}px`;
  });
  hit.addEventListener("pointerleave", () => { tip.hidden = true; xh.setAttribute("visibility", "hidden"); dots.forEach((d) => d.setAttribute("visibility", "hidden")); });
  return el("div", { class: "chart" }, el("div", { class: "panel-title", text: panel.title }), svg);
}

function dataTable(panels) {
  const head = el("tr", {}, el("th", { text: "t" }), ...panels.flatMap((p) => p.series.map((s) => el("th", { text: `${p.title} · ${s.name}` }))));
  const n = panels[0].series[0].values.length;
  const rows = Array.from({ length: n }, (_, i) => el("tr", {}, el("td", { text: String(i) }), ...panels.flatMap((p) => p.series.map((s) => el("td", { text: s.values[i].toFixed(4) })))));
  return el("div", { class: "table-wrap" }, el("table", { class: "data-table" }, el("thead", {}, head), el("tbody", {}, ...rows)));
}

// ------------------------------------------------------------------ navigazione
let ctx = { cleanup: [] };
function showCurrentExperiment() {
  $('#exp-list [aria-current="true"]').scrollIntoView({ block: "nearest", inline: "center" });
}
function renderSidebar(current) {
  $("#exp-list").replaceChildren(...EXPERIMENTS.map((e) => el("button", { class: "exp-item", "aria-current": String(e.id === current), onclick: () => (location.hash = e.id) },
    el("span", { class: "exp-num", text: e.id }), el("span", { class: "exp-name", text: e.name }),
    el("span", { class: "exp-tags" }, el("span", { class: "mini", text: e.time }), el("span", { class: "mini", text: e.mem ? "con memoria" : "senza memoria" })))));
  showCurrentExperiment();
}
function route() {
  const id = (location.hash || "#07").slice(1);
  const exp = EXPERIMENTS.find((e) => e.id === id) || EXPERIMENTS[EXPERIMENTS.length - 1];
  ctx.cleanup.forEach((f) => f());
  ctx = { cleanup: [] };
  $("#tooltip").hidden = true;
  renderSidebar(exp.id);
  $("#exp-kicker").textContent = `Esperimento ${exp.id}`;
  $("#exp-title").textContent = exp.name;
  $("#exp-desc").textContent = exp.desc;
  if (exp.tca.n) renderClass(exp, exp.tca);
  else {
    $("#exp-badges").replaceChildren();
    $("#exp-tca").replaceChildren();
  }
  const table = $("#table");
  table.replaceChildren();
  exp.build(exp, table, ctx);
}
window.addEventListener("hashchange", route);
window.matchMedia("(max-width: 760px)").addEventListener("change", showCurrentExperiment);
route();
