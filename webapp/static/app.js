"use strict";

const ARROW = { N: "↑", E: "→", S: "↓", O: "←" };
const DIRS = ["N", "E", "S", "O"];

const EXPERIMENTS = [
  {
    id: "01", name: "Chiusura diretta e incrociata",
    line: "Cambiare come si chiude l'anello equivale a permutare i pesi.",
    desc: "Rete 2-3-2 con tanh chiusa ad anello. Con la chiusura incrociata e gli stessi pesi l'evoluzione cambia; con i pesi B (colonne d'ingresso scambiate, input iniziale scambiato) coincide con la diretta neurone per neurone.",
    kind: "chart", api: "/api/exp01", dashed: [false, false, true],
    time: "perpetua", tca: { cut: "O", n: 2, I: 2, O: 2, IO: 2 },
  },
  {
    id: "02", name: "Versione stretta sulle reti caotiche",
    line: "Stesso input, stessi O1 e O2: il primo passo è l'ostacolo.",
    desc: "Si sceglie una rete caotica e si cercano numericamente pesi per la chiusura incrociata che, con lo stesso input, riproducano O1 e O2. L'errore resta piccolo ma non nullo, e il caos lo amplifica in pochi passi. Il calcolo richiede qualche secondo.",
    kind: "chart", api: "/api/exp02", dashed: [false, false],
    time: "perpetua", tca: { cut: "O", n: 2, I: 2, O: 2, IO: 2 },
  },
  {
    id: "03", name: "Il punto di taglio è arbitrario",
    line: "2-3-2 tagliata su O e 3-2-3 tagliata su H sono la stessa rete.",
    desc: "La stessa rete, letta tagliando l'anello sui neuroni nascosti, diventa una 3-2-3 con gli stessi pesi. La sua uscita ripercorre esattamente i neuroni nascosti della 2-3-2: le linee coincidono.",
    kind: "chart", api: "/api/exp03", dashed: [false, true],
    time: "perpetua", tca: { cut: "H (3-2-3)", n: 3, I: 3, O: 3, IO: 3 },
  },
  {
    id: "04", name: "Labirinto: il raccontatore",
    line: "Una foto 8×8 in ingresso, la sequenza dei passi in uscita.",
    desc: "Applicazione troncabile. L'input è la foto di un labirinto; la rete chiusa (pesi costruiti, regola della mano destra) racconta un passo per giro dell'anello e si zittisce all'uscita. Usa Step per far fare alla rete un giro alla volta.",
    kind: "maze", api: "/api/exp04",
    time: "troncabile", tca: { cut: "stato", n: 138, I: 138, O: 4, IO: 4, label: "input" },
  },
  {
    id: "05", name: "Labirinto con chiave: memoria",
    line: "Input successivi: la rete ricorda la chiave solo se glielo lasciamo fare.",
    desc: "L'uscita si apre solo con la chiave. Invia l'input 1 (labirinto con chiave), fai uscire la rete, poi invia l'input 2 (labirinto senza chiave) scegliendo quali neuroni l'input sovrascrive: la memoria è ciò che resta.",
    kind: "maze", api: "/api/exp05", withKey: true,
    time: "troncabile",
    tca: { cut: "stato", n: 203, I: 203, O: 4, IO: 4, label: "input 1" },
    tcaByConfig: {
      "C0 reset completo": { cut: "stato", n: 203, I: 203, O: 4, IO: 4, label: "input 2 · C0" },
      "C1 ricorda la chiave": { cut: "stato", n: 203, I: 202, O: 4, IO: 4, label: "input 2 · C1" },
      "C2 ricorda troppo": { cut: "stato", n: 203, I: 128, O: 4, IO: 0, label: "input 2 · C2" },
    },
  },
];

const $ = (sel, root = document) => root.querySelector(sel);
const el = (tag, attrs = {}, ...kids) => {
  const n = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs)) {
    if (k === "class") n.className = v;
    else if (k === "text") n.textContent = v;
    else if (k.startsWith("on")) n.addEventListener(k.slice(2), v);
    else n.setAttribute(k, v);
  }
  for (const c of kids) if (c != null) n.append(c);
  return n;
};
const svgEl = (tag, attrs = {}) => {
  const n = document.createElementNS("http://www.w3.org/2000/svg", tag);
  for (const [k, v] of Object.entries(attrs)) n.setAttribute(k, v);
  return n;
};

async function api(path, body = {}) {
  const r = await fetch(path, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) });
  const data = await r.json();
  if (data.error) throw new Error(data.error);
  return data;
}

let cleanup = () => {};

// ------------------------------------------------------------------ classificazione (teoria della mente)
const TIME_HINT = {
  troncabile: "Il prodotto è un racconto finito: la sequenza degli output fino al taglio.",
  perpetua: "Il prodotto è il funzionamento continuo: si osserva l'evoluzione finché la rete gira.",
};
const REGIONS_TCA = [
  { key: "e", name: "eco", hint: "scritti e letti" },
  { key: "s", name: "ingresso puro", hint: "scritti, non letti" },
  { key: "v", name: "memoria visibile", hint: "letti, non scritti" },
  { key: "l", name: "memoria latente", hint: "né scritti né letti" },
];
const pct = (x) => `${(100 * x).toFixed(x > 0 && x < 0.01 ? 1 : x < 0.1 ? 1 : 0)}%`;

function tcaFractions(t) {
  const e = t.IO / t.n, s = (t.I - t.IO) / t.n, v = (t.O - t.IO) / t.n;
  return { e, s, v, l: 1 - e - s - v, iota: t.I / t.n, omega: t.O / t.n, sigma: e, mu: 1 - t.I / t.n };
}

function renderClass(exp, t, extraNote) {
  const box = $("#exp-class");
  box.replaceChildren();
  const f = tcaFractions(t);
  const memory = f.mu > 0;
  box.append(el("div", { class: "badges" },
    el("span", { class: `badge time-${exp.time}`, title: TIME_HINT[exp.time], text: exp.time === "troncabile" ? "Troncabile" : "Perpetua" }),
    el("span", { class: `badge ${memory ? "mem-yes" : "mem-no"}`, title: memory ? "Una parte dello stato sopravvive al nuovo input." : "L'input sovrascrive un taglio completo: nessuna memoria.", text: memory ? "Con memoria" : "Senza memoria" }),
    el("span", { class: "badge neutral", title: "Strato di taglio su cui si scrive e si legge", text: `taglio: ${t.cut} · n = ${t.n}` }),
    t.label ? el("span", { class: "badge neutral", text: t.label }) : null));

  const bar = el("div", { class: "tca-bar", role: "img", "aria-label": REGIONS_TCA.map((r) => `${r.name} ${pct(f[r.key])}`).join(", ") });
  REGIONS_TCA.forEach((r, i) => {
    if (f[r.key] <= 0) return;
    bar.append(el("span", { class: "tca-seg", style: `flex-grow:${f[r.key]};background:var(--series-${i + 1})`, title: `${r.name}: ${pct(f[r.key])} (${r.hint})` }));
  });
  const leg = el("div", { class: "tca-legend" });
  REGIONS_TCA.forEach((r, i) => leg.append(el("span", { class: "key" }, el("i", { style: `background:var(--series-${i + 1})` }),
    el("b", { text: pct(f[r.key]) }), el("span", { text: ` ${r.name}` }))));
  const idx = el("div", { class: "tca-idx" },
    ...[["ι ingresso", f.iota], ["ω uscita", f.omega], ["σ sovrapposizione", f.sigma], ["μ memoria", f.mu]].map(([k, v]) =>
      el("span", {}, el("span", { text: `${k} ` }), el("b", { text: pct(v) }))));
  box.append(el("div", { class: "tca" }, el("div", { class: "tca-title", text: "Teoria della mente · configurazione d'anello" }), bar, leg, idx,
    extraNote ? el("div", { class: "tca-note", text: extraNote }) : null));
}

// ------------------------------------------------------------------ navigazione
function renderSidebar(current) {
  const nav = $("#exp-list");
  nav.replaceChildren();
  for (const e of EXPERIMENTS) {
    const b = el("button", { class: "exp-item", "aria-current": String(e.id === current), onclick: () => (location.hash = e.id) },
      el("span", { class: "exp-num", text: e.id }),
      el("span", { class: "exp-name", text: e.name }),
      el("span", { class: "exp-line", text: e.line }));
    nav.append(b);
  }
}

function route() {
  const id = (location.hash || "#04").slice(1);
  const exp = EXPERIMENTS.find((e) => e.id === id) || EXPERIMENTS[3];
  cleanup();
  cleanup = () => {};
  renderSidebar(exp.id);
  $("#exp-kicker").textContent = `Esperimento ${exp.id}`;
  $("#exp-title").textContent = exp.name;
  $("#exp-desc").textContent = exp.desc;
  renderClass(exp, exp.tca);
  const table = $("#table");
  table.replaceChildren();
  if (exp.kind === "chart") chartView(exp, table);
  else mazeView(exp, table);
}

// ------------------------------------------------------------------ grafici (esperimenti 01-03)
function chartView(exp, root) {
  const out = el("div", { class: "stack" });
  const btn = el("button", { class: "primary", text: "Nuova rete casuale" });
  const tableBtn = el("button", { text: "Mostra tabella" });
  const note = el("span", { class: "tcount" });
  root.append(el("div", { class: "toolbar" }, btn, tableBtn, note), out);
  let showTable = false;
  let last = null;

  const draw = () => {
    out.replaceChildren();
    if (!last) return;
    const facts = el("div", { class: "facts" });
    for (const [k, v] of last.facts) facts.append(el("div", { class: "fact" }, el("div", { class: "v", text: v }), el("div", { class: "k", text: k })));
    out.append(facts);
    const card = el("div", { class: "card" });
    card.append(legend(last.panels[0].series.map((s) => s.name), exp.dashed));
    const panels = el("div", { class: "panels" });
    for (const p of last.panels) panels.append(lineChart(p, exp.dashed));
    card.append(panels);
    if (showTable) card.append(dataTable(last.panels));
    out.append(card);
  };

  const load = async () => {
    btn.disabled = true;
    note.textContent = "la rete gira…";
    try {
      last = await api(exp.api, {});
      note.textContent = "";
    } catch (e) {
      note.replaceChildren(el("span", { class: "err", text: e.message }));
    }
    btn.disabled = false;
    draw();
  };
  btn.onclick = load;
  tableBtn.onclick = () => {
    showTable = !showTable;
    tableBtn.textContent = showTable ? "Nascondi tabella" : "Mostra tabella";
    draw();
  };
  load();
}

function legend(names, dashed) {
  const lg = el("div", { class: "legend" });
  names.forEach((n, i) => {
    const s = svgEl("svg", { width: 22, height: 10 });
    s.append(svgEl("line", { x1: 1, y1: 5, x2: 21, y2: 5, stroke: `var(--series-${i + 1})`, "stroke-width": 2.5, "stroke-dasharray": dashed[i] ? "5 3" : "none", "stroke-linecap": "round" }));
    lg.append(el("span", { class: "key" }, s, el("span", { text: n })));
  });
  return lg;
}

function lineChart(panel, dashed) {
  const W = 1000, H = 190, m = { l: 40, r: 14, t: 10, b: 24 };
  const n = panel.series[0].values.length;
  const x = (i) => m.l + (i / Math.max(1, n - 1)) * (W - m.l - m.r);
  const y = (v) => m.t + ((1 - v) / 2) * (H - m.t - m.b); // dominio fisso (-1, 1): l'intervallo della tanh
  const svg = svgEl("svg", { viewBox: `0 0 ${W} ${H}`, role: "img", "aria-label": `${panel.title} nel tempo` });
  const ax = svgEl("g", { class: "axis" });
  for (const v of [-1, -0.5, 0, 0.5, 1]) {
    ax.append(svgEl("line", { class: v === 0 ? "gridline zero" : "gridline", x1: m.l, x2: W - m.r, y1: y(v), y2: y(v) }));
    const t = svgEl("text", { x: m.l - 8, y: y(v) + 4, "text-anchor": "end" });
    t.textContent = v.toString();
    ax.append(t);
  }
  const step = Math.ceil(n / 10);
  for (let i = 0; i < n; i += step) {
    const t = svgEl("text", { x: x(i), y: H - 6, "text-anchor": "middle" });
    t.textContent = String(i);
    ax.append(t);
  }
  svg.append(ax);
  panel.series.forEach((s, si) => {
    const d = s.values.map((v, i) => `${i ? "L" : "M"}${x(i).toFixed(1)},${y(v).toFixed(1)}`).join("");
    svg.append(svgEl("path", { d, fill: "none", stroke: `var(--series-${si + 1})`, "stroke-width": 2, "stroke-linejoin": "round", "stroke-linecap": "round", "stroke-dasharray": dashed[si] ? "7 5" : "none" }));
  });
  const xh = svgEl("line", { class: "xhair", y1: m.t, y2: H - m.b, visibility: "hidden" });
  const dots = panel.series.map((_, si) => svgEl("circle", { r: 4.5, fill: `var(--series-${si + 1})`, stroke: "var(--surface-1)", "stroke-width": 2, visibility: "hidden" }));
  svg.append(xh, ...dots);
  const hit = svgEl("rect", { x: m.l, y: 0, width: W - m.l - m.r, height: H, fill: "transparent" });
  svg.append(hit);
  const tip = $("#tooltip");
  hit.addEventListener("pointermove", (ev) => {
    const r = svg.getBoundingClientRect();
    const px = ((ev.clientX - r.left) / r.width) * W;
    const i = Math.max(0, Math.min(n - 1, Math.round(((px - m.l) / (W - m.l - m.r)) * (n - 1))));
    xh.setAttribute("x1", x(i)); xh.setAttribute("x2", x(i)); xh.setAttribute("visibility", "visible");
    tip.replaceChildren(el("div", { class: "tt-head", text: `${panel.title} · t = ${i}` }));
    panel.series.forEach((s, si) => {
      dots[si].setAttribute("cx", x(i)); dots[si].setAttribute("cy", y(s.values[i])); dots[si].setAttribute("visibility", "visible");
      const key = svgEl("svg", { width: 14, height: 8 });
      key.append(svgEl("line", { x1: 1, y1: 4, x2: 13, y2: 4, stroke: `var(--series-${si + 1})`, "stroke-width": 2.5, "stroke-dasharray": dashed[si] ? "4 2" : "none" }));
      tip.append(el("div", { class: "tt-row" }, key, el("b", { text: s.values[i].toFixed(4) }), el("span", { text: s.name })));
    });
    tip.hidden = false;
    const tw = tip.offsetWidth;
    tip.style.left = `${ev.clientX + 16 + tw > innerWidth ? ev.clientX - tw - 16 : ev.clientX + 16}px`;
    tip.style.top = `${ev.clientY + 12}px`;
  });
  hit.addEventListener("pointerleave", () => {
    tip.hidden = true;
    xh.setAttribute("visibility", "hidden");
    dots.forEach((d) => d.setAttribute("visibility", "hidden"));
  });
  return el("div", { class: "chart" }, el("div", { class: "panel-title", text: panel.title }), svg);
}

function dataTable(panels) {
  const head = el("tr", {}, el("th", { text: "t" }));
  for (const p of panels) for (const s of p.series) head.append(el("th", { text: `${p.title} · ${s.name}` }));
  const body = el("tbody");
  const n = panels[0].series[0].values.length;
  for (let i = 0; i < n; i++) {
    const tr = el("tr", {}, el("td", { text: String(i) }));
    for (const p of panels) for (const s of p.series) tr.append(el("td", { text: s.values[i].toFixed(4) }));
    body.append(tr);
  }
  return el("div", { class: "table-wrap" }, el("table", { class: "data-table" }, el("thead", {}, head), body));
}

// ------------------------------------------------------------------ labirinto (esperimenti 04-05)
function mazeView(exp, root) {
  const S = { input: null, state: null, decoded: null, t: 0, trail: new Map(), tape: [], voice: [], last: null, playing: false, timer: null, busy: false };
  const MAX_PLAY = 300;

  // barra degli strumenti
  const bar = el("div", { class: "toolbar" });
  let configSel = null;
  if (exp.withKey) {
    configSel = el("select", { "aria-label": "Neuroni sovrascritti dall'input 2" },
      el("option", { value: "C0 reset completo", text: "C0 · scrive tutto (memoria 0%)" }),
      el("option", { value: "C1 ricorda la chiave", text: "C1 · tutto tranne CHIAVE (memoria 0,5%)" }),
      el("option", { value: "C2 ricorda troppo", text: "C2 · solo la foto (memoria 37%)" }));
    configSel.value = "C1 ricorda la chiave";
    configSel.addEventListener("change", () => renderClass(exp, exp.tcaByConfig[configSel.value], "Anteprima: configurazione che userà il prossimo input 2."));
    bar.append(
      el("button", { class: "primary", text: "Invia input 1 · labirinto con chiave", onclick: () => sendInput(1) }),
      el("button", { class: "primary", text: "Invia input 2 · labirinto senza chiave", onclick: () => sendInput(2) }),
      configSel);
  } else {
    bar.append(el("button", { class: "primary", text: "Invia nuovo input", onclick: () => sendInput(1) }));
  }
  const stepBtn = el("button", { text: "Step ▸|", title: "Un giro dell'anello (tasto →)", onclick: () => stepOnce() });
  const playBtn = el("button", { text: "▶ Esegui", title: "Esegui / pausa (barra spaziatrice)", onclick: () => togglePlay() });
  const speed = el("input", { type: "range", min: "1", max: "20", value: "6", "aria-label": "Passi al secondo" });
  const tcount = el("span", { class: "tcount" });
  bar.append(el("span", { class: "sep" }), stepBtn, playBtn, el("label", { class: "speed" }, "velocità", speed), tcount);
  root.append(bar);

  // tavolo
  const board = el("div", { class: "board", role: "grid", "aria-label": "Labirinto" });
  const boardLegend = el("div", { class: "board-legend" },
    el("span", {}, el("i", { style: "background:var(--wall)" }), "muro"),
    el("span", {}, el("i", { style: "background:var(--trail)" }), "celle percorse"),
    el("span", {}, el("i", { style: "background:var(--here);border-radius:50%" }), "la rete, con la direzione in cui guarda"),
    el("span", { text: "U = uscita" }),
    exp.withKey ? el("span", { text: "🔑 = chiave" }) : null);
  const status = el("div", { class: "status" });
  const regs = el("div", { class: "regs" });
  const memNote = el("div", { class: "mem-note" });
  const hiddenCount = el("div", { class: "hidden-count" });
  const fired = el("ul", { class: "fired" });
  const tape = el("div", { class: "tape" });
  const voice = el("div", { class: "voice" });

  root.append(el("div", { class: "stack" },
    el("div", { class: "maze-layout" },
      el("div", { class: "card" }, el("h3", { text: "Input · foto 8×8" }), board, boardLegend, status),
      el("div", { class: "stack" },
        el("div", { class: "card" }, el("h3", { text: "Stato dell'anello (strato di taglio)" }), regs, memNote),
        el("div", { class: "card" }, el("h3", { text: "Ultimo giro · neuroni nascosti attivi" }), hiddenCount, fired))),
    el("div", { class: "card" }, el("h3", { text: "Racconto · neuroni monitorati R (direzione del passo)" }), tape, voice)));

  function drawBoard() {
    board.replaceChildren();
    const inp = S.input;
    if (!inp) return;
    const pos = S.decoded.pos;
    for (let r = 0; r < 8; r++) for (let c = 0; c < 8; c++) {
      const wall = inp.maze[r][c] === 1;
      const k = `${r},${c}`;
      const cell = el("div", { class: "cell" + (wall ? " wall" : S.trail.has(k) ? " trail" : ""), role: "gridcell", "aria-label": `(${r}, ${c}) ${wall ? "muro" : "libero"}` });
      if (r === inp.exit[0] && c === inp.exit[1]) cell.append(el("span", { class: "tag", text: "U" }));
      if (r === inp.entry[0] && c === inp.entry[1]) cell.append(el("span", { class: "tag", text: "in" }));
      if (inp.key && r === inp.key[0] && c === inp.key[1]) cell.append(el("span", { class: "key" + (S.decoded.CHIAVE ? " taken" : ""), text: "🔑" }));
      if (pos && r === pos[0] && c === pos[1]) cell.append(el("div", { class: "here", text: ARROW[S.decoded.D] || "•" }));
      else if (S.trail.has(k)) cell.append(el("span", { text: ARROW[S.trail.get(k)] }));
      board.append(cell);
    }
  }

  function leds(active) {
    return el("div", { class: "leds" }, ...DIRS.map((d) => el("span", { class: "led" + (active === d ? " on" : ""), text: d })));
  }
  function reg(name, value, extra) {
    return el("div", { class: "reg" }, el("div", { class: "rn", text: name }), extra || el("div", { class: "rv", text: value }));
  }

  function drawRegs() {
    regs.replaceChildren();
    const d = S.decoded;
    if (!d) return;
    regs.append(
      reg("P · posizione", d.pos ? `(${d.pos[0]}, ${d.pos[1]})` : "—"),
      reg("D · dove guarda", null, leds(d.D)),
      reg("R · passo fatto (letto)", null, leds(d.R)),
      reg("STOP", d.STOP ? "acceso" : "spento"));
    if (exp.withKey) regs.append(reg("CHIAVE (memoria)", d.CHIAVE ? "in tasca" : "no"));
    regs.append(reg("VOCE · narratore", String(d.VOCE)));
    memNote.replaceChildren();
    if (S.input) {
      const n = S.input.n_state;
      if (S.input.config) {
        memNote.append(el("span", { text: `Ultimo input: ${S.input.config}. Memoria strutturale ` }), el("b", { text: `${S.input.memory_pct}%` }),
          el("span", { text: ` dello stato (${n} neuroni).` }));
      } else {
        memNote.append(el("span", { text: `Lo stato ha ${n} neuroni: il labirinto viene ricopiato a ogni giro. Si leggono solo i 4 neuroni R (o il narratore).` }));
      }
    }
  }

  function drawFired() {
    fired.replaceChildren();
    hiddenCount.replaceChildren();
    if (!S.last) {
      hiddenCount.textContent = S.input ? "Premi Step: la rete fa un giro dell'anello." : "Invia un input per iniziare.";
      return;
    }
    hiddenCount.append(el("b", { text: String(S.last.hidden_active) }), el("span", { text: ` attivi su ${S.last.hidden_total}, di cui ` }),
      el("b", { text: String(S.last.copies_active) }), el("span", { text: " ricopiano la foto. Le regole attive:" }));
    for (const f of S.last.fired) fired.append(el("li", {}, el("div", { class: "if", text: `se ${f.if}` }), el("div", { class: "then", text: `→ ${f.then}` })));
    if (!S.last.fired.length) fired.append(el("li", {}, el("div", { class: "if", text: "nessuna regola oltre alla copia della foto" })));
  }

  function drawTape() {
    tape.replaceChildren();
    S.tape.forEach((item, i) => {
      if (item.brk) tape.append(el("span", { class: "brk", text: item.brk }));
      else tape.append(el("span", { class: "a" + (i === S.tape.length - 1 ? " last" : ""), text: ARROW[item.d], title: `t = ${item.t}` }));
    });
    voice.textContent = S.voice.length ? `VOCE: ${S.voice.join(" ")}` : "";
  }

  function drawStatus(msg) {
    const d = S.decoded;
    if (msg) status.textContent = msg;
    else if (!S.input) status.textContent = "";
    else if (d.STOP) status.textContent = "STOP · il racconto è finito: la rete tace e lo stato non cambia più (punto fisso).";
    else if (exp.withKey && !d.CHIAVE) status.textContent = "Senza chiave l'uscita non si apre: la rete ci passa sopra e continua.";
    else status.textContent = "";
    tcount.replaceChildren(el("span", { text: "giro t = " }), el("b", { text: String(S.t) }));
    stepBtn.disabled = !S.state || S.busy;
  }

  function drawAll(msg) {
    drawBoard(); drawRegs(); drawFired(); drawTape(); drawStatus(msg);
  }

  async function sendInput(which) {
    stopPlay();
    S.busy = true;
    try {
      let data;
      if (exp.withKey) data = await api(`${exp.api}/input`, { which, state: which === 2 ? S.state : null, config: configSel.value });
      else data = await api(`${exp.api}/new`, {});
      const continuing = exp.withKey && which === 2 && S.state;
      if (exp.tcaByConfig) renderClass(exp, which === 2 && S.state ? exp.tcaByConfig[configSel.value] : exp.tca);
      S.input = data; S.state = data.state; S.decoded = data.decoded; S.t = 0; S.last = null;
      S.trail = new Map();
      if (continuing) {
        S.tape.push({ brk: `input 2 · ${data.config.split(" ")[0]}` });
        S.voice.push("|");
      } else {
        S.tape = exp.withKey ? [{ brk: "input 1" }] : [];
        S.voice = [];
      }
    } catch (e) {
      drawStatus(`Errore: ${e.message}`);
      S.busy = false;
      return;
    }
    S.busy = false;
    drawAll();
  }

  async function stepOnce() {
    if (!S.state || S.busy) return false;
    S.busy = true;
    try {
      const prev = S.decoded.pos;
      const r = await api(`${exp.api}/step`, { state: S.state });
      S.state = r.state; S.decoded = r.decoded; S.last = r; S.t += 1;
      if (r.decoded.R) {
        if (prev) S.trail.set(`${prev[0]},${prev[1]}`, r.decoded.R);
        S.tape.push({ d: r.decoded.R, t: S.t });
      }
      S.voice.push(String(Math.round(r.decoded.VOCE)));
    } catch (e) {
      S.busy = false;
      stopPlay();
      drawStatus(`Errore: ${e.message}`);
      return false;
    }
    S.busy = false;
    drawAll();
    return !S.decoded.STOP;
  }

  function togglePlay() {
    if (S.playing) return stopPlay();
    if (!S.state) return;
    S.playing = true;
    playBtn.textContent = "⏸ Pausa";
    let n = 0;
    const tick = async () => {
      if (!S.playing) return;
      const goOn = await stepOnce();
      n += 1;
      if (!goOn) return stopPlay();
      if (n >= MAX_PLAY) {
        stopPlay();
        drawStatus(`Troncato a forza dopo ${MAX_PLAY} giri: la rete non ha trovato l'uscita.`);
        return;
      }
      S.timer = setTimeout(tick, 1000 / Number(speed.value));
    };
    tick();
  }

  function stopPlay() {
    S.playing = false;
    clearTimeout(S.timer);
    playBtn.textContent = "▶ Esegui";
  }

  const onKey = (ev) => {
    if (ev.target.closest("select, input")) return;
    if (ev.key === "ArrowRight") { ev.preventDefault(); stepOnce(); }
    if (ev.key === " ") { ev.preventDefault(); togglePlay(); }
  };
  document.addEventListener("keydown", onKey);
  cleanup = () => { stopPlay(); document.removeEventListener("keydown", onKey); };

  drawAll();
  sendInput(1);
}

window.addEventListener("hashchange", route);
route();
