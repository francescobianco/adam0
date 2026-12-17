"use strict";

// Banchi 08–10. La scheda mantiene la fotografia, il server esegue le reti.
function labPanel(tipo, titolo, ...figli) {
  return el("section", { class: `comp k-${tipo}` },
    el("div", { class: "comp-head" }, el("span", { class: "comp-title", text: titolo })),
    el("div", { class: "comp-body col" }, ...figli));
}
function labSelect(nome, opzioni) {
  return el("select", { "aria-label": nome }, ...opzioni.map(([value, text]) => el("option", { value, text })));
}
function labInputs(cpuIniziale, ramIniziale) {
  function carico(nome, valore) {
    const input = el("input", { type: "range", min: 0, max: 100, value: valore, "aria-label": nome });
    const output = el("output", { class: "num", text: `${valore}%` });
    input.oninput = () => { output.textContent = `${input.value}%`; };
    return [input, el("label", { class: "lab-slider" }, nome, input, output)];
  }
  const [cpu, c] = carico("CPU", cpuIniziale), [ram, r] = carico("RAM", ramIniziale);
  const inverti = el("button", { text: "Scambia i carichi", onclick() {
    [cpu.value, ram.value] = [ram.value, cpu.value];
    cpu.oninput(); ram.oninput();
  } });
  return { panel: labPanel("input", "Corpo simulato", c, r, inverti),
    values: () => ({ cpu: cpu.value / 100, ram: ram.value / 100 }) };
}
function labStats(valori) {
  return el("div", { class: "lab-stats" }, ...valori.map(([nome, valore]) =>
    el("div", { class: "fact" }, el("div", { class: "k", text: nome }), el("div", { class: "v", text: valore }))));
}
function labLayout(root, tools, output) {
  const box = el("div", { class: "lab" }, el("div", { class: "col" }, ...tools), el("div", { class: "col" }, ...output));
  root.append(box);
  return box;
}

function benchSync(exp, root, ctx) {
  const labels = ["A", "B", "C", "D"];
  const gain = labSelect("Guadagno", [["1", "Conserva · ×1"], ["0.8", "Attenua · ×0,8"], ["-1", "Inverte il segno · ×−1"]]);
  const reverse = el("input", { type: "checkbox" });
  const matrix = el("div", { class: "sync-matrix" });
  const history = el("div", { class: "table-wrap sync-table" });
  const run = el("button", { text: "Esegui" }), step = el("button", { text: "Un tick", class: "primary" });
  const reset = el("button", { text: "Azzera" });
  const count = el("span", { class: "clock-t" }), status = el("div", { class: "muted", role: "status" });
  const buttons = el("div", { class: "col" });
  let state = [0, 0, 0, 0], pulses = [1, null, null, null], t = 0, timer, busy = false, running = false;
  const righe = [];
  function draw() {
    count.textContent = `t = ${t}`;
    matrix.replaceChildren(...labels.map((nome, i) => {
      const value = state[i], attesa = pulses[i];
      const dots = Array.from({ length: i ? 10 : 5 }, (_, j) => el("i", {
        style: j === 0 && value ? `background:var(--series-${value > 0 ? 1 : 2});opacity:${Math.max(.15, Math.abs(value))}` : "" }));
      return el("div", { class: "sync-node" },
        el("span", { class: "muted", text: `${nome} · ${i ? 10 : 5} neuroni` }),
        el("strong", { text: value.toFixed(3) }), el("div", { class: "sync-dots" }, ...dots),
        el("small", { text: attesa == null ? "" : `in coda ${attesa > 0 ? "+" : ""}${attesa}` }));
    }));
    status.textContent = pulses.some(x => x != null) ? "Gli impulsi entrano al prossimo tick." : "Nessuna scrittura in coda.";
  }
  function record() {
    righe.unshift(el("tr", {}, el("td", { text: t }),
      ...state.map(x => el("td", { text: x.toFixed(3), class: x > 0 ? "pos" : x < 0 ? "neg" : "" }))));
    if (righe.length > 32) righe.pop();
    history.replaceChildren(el("table", { class: "data-table" }, el("thead", {}, el("tr", {},
      ...["Tick", ...labels].map(x => el("th", { text: x })))), el("tbody", {}, ...righe)));
    draw();
  }
  for (const [i, l] of labels.entries()) {
    buttons.append(el("div", { class: "row" }, el("b", { text: l }), ...[1, -1, 0].map(value =>
      el("button", { text: value > 0 ? "+1" : String(value), "aria-label": `${l} impulso ${value}`,
        onclick() { pulses[i] = pulses[i] === value ? null : value; draw(); } }))));
  }
  function stop() { clearTimeout(timer); running = false; run.textContent = "Esegui"; }
  async function tick() {
    if (busy) return;
    busy = step.disabled = reset.disabled = true;
    const pending = pulses;
    pulses = [null, null, null, null];
    try {
      const r = await api("/api/exp08/step", { state, pulses: pending, gain: Number(gain.value), reverse: reverse.checked });
      state = r.state;
      t++; record();
    } catch (e) { stop(); pulses = pending; status.textContent = e.message; }
    finally { busy = step.disabled = reset.disabled = false; }
    if (running) timer = setTimeout(tick, 500);
  }
  step.onclick = () => { stop(); tick(); };
  run.onclick = () => { if (running) stop(); else { running = true; run.textContent = "Pausa"; tick(); } };
  reset.onclick = () => { stop(); t = 0; state = [0, 0, 0, 0]; pulses.fill(null); righe.length = 0; record(); };
  const key = e => {
    if (e.target.closest("input,button,select")) return;
    if (e.key === "ArrowRight") { e.preventDefault(); step.click(); }
    if (e.key === " ") { e.preventDefault(); run.click(); }
  };
  document.addEventListener("keydown", key);
  ctx.cleanup.push(() => { stop(); document.removeEventListener("keydown", key); });
  labLayout(root, [
    labPanel("tool", "Clock globale", count, el("div", { class: "row" }, step, run, reset),
      el("label", {}, reverse, " Calcola in ordine D → A"), gain),
    labPanel("input", "Sovrascrivi il primo neurone", buttons, status,
      el("small", { class: "muted", text: "Premi di nuovo lo stesso valore per annullarlo. Il valore 0 cancella un impulso in transito." })),
  ], [
    labPanel("net", "Anello · A → B → C → D → A", matrix,
      el("div", { class: "muted", text: "Segui il primo impulso. All’arrivo in B, metti −1 in C. I due segnali viaggeranno insieme." })),
    labPanel("probe", "Traccia dopo lo scambio dei buffer · ultimi 32 tick", history),
  ]);
  record();
}

const GRAFT_NAMES = {
  ospite: "Ospite", casuale_fisso: "Casuale · fisso", qwen_fisso: "Qwen · fisso",
  casuale_adattato: "Casuale · adattato", qwen_adattato: "Qwen · adattato",
};
function labResults(rows) {
  const protocol = labSelect("Protocollo", [["False", "Standard"], ["True", "Sostituzione difficile"]]);
  const seed = labSelect("Seme", [["", "Tutti gli 8 semi"], ...Array.from({ length: 8 }, (_, i) => [i, `Seme ${i}`])]);
  const tab = el("div", { class: "table-wrap" });
  function draw() {
    const keys = ["carichi_0", "carichi_8", "accordo_8", "carichi_63"];
    const body = Object.entries(GRAFT_NAMES).map(([nome, etichetta]) => {
      const rr = rows.filter(r => r.difficile === protocol.value && r.condizione === nome && (!seed.value || r.seme === seed.value));
      return el("tr", {}, el("th", { scope: "row", text: etichetta }), ...keys.map(k => {
        const media = rr.reduce((s, r) => s + Number(r[k]), 0) / rr.length;
        return el("td", { text: `${(media * 100).toFixed(1)}%`, style: `--accuracy:${100 * media}%` });
      }));
    });
    tab.replaceChildren(el("table", { class: "data-table lab-results" }, el("thead", {}, el("tr", {},
      ...["Condizione", "Carichi · 0", "Carichi · 8", "Accordo · 8", "Carichi · 63"].map(t => el("th", { text: t })))),
      el("tbody", {}, ...body)));
  }
  protocol.onchange = seed.onchange = draw;
  draw();
  return labPanel("probe", "Risultati registrati · accuratezza per ritardo in giri",
    el("div", { class: "row" }, protocol, seed), tab,
    el("div", { class: "muted", text: "64 prove per seme. «Carichi» indica quante volte la rete ricorda se CPU e RAM superavano il 50%. «Accordo» misura se riconosce quando entrambe erano dallo stesso lato della soglia. Il caso vale il 50%." }));
}

async function benchGraft(exp, root, ctx) {
  const info = await labInfo(exp, root, ctx);
  if (!info) return;
  const body = labInputs(80, 23);
  const condition = labSelect("Circuito", Object.entries(GRAFT_NAMES));
  if (info.available) condition.value = "qwen_adattato";
  else for (const option of [...condition.options].slice(1)) option.disabled = true;
  const off = el("input", { type: "checkbox" });
  const chart = el("div", {}), stats = el("div", {}), status = el("div", { class: "muted", role: "status" });
  const event = el("button", { class: "primary", text: "Scrivi evento" });
  const step = el("button", { text: "+1 giro" }), more = el("button", { text: "+8 giri" });
  const reset = el("button", { text: "Azzera" });
  let state = null, path = [[0, 0, 0]];
  const keys = ["CPU", "RAM", "Accordo"];
  function draw() {
    stats.replaceChildren(labStats([["Giri", path.length - 1], ...keys.map((k, i) => [k, path.at(-1)[i].toFixed(3)])]));
    chart.replaceChildren(legend(keys, [false, false, false]), lineChart({
      title: "Attivazioni del registro · ultimi 64 giri",
      series: keys.map((name, i) => ({ name, values: path.slice(-65).map(p => p[i]) })),
    }, [false, false, false]));
  }
  const rack = labLayout(root, [
    body.panel, labPanel("net", "Ramo ricorrente · seme 0", condition,
      el("label", {}, off, " Scollega il donatore"), event, el("div", { class: "row" }, step, more, reset), status,
      el("p", { class: "muted", text: info.available ? "Scrivi un evento, scambia i carichi e avanza di otto giri. Azzera prima di confrontare un altro circuito." : "Per provare i donatori esegui make donatore e ricarica la pagina." })),
  ], [labPanel("output", "Sonda della memoria", stats, chart), labResults(info.rows)]);
  async function advance(steps, isEvent) {
    rack.inert = true;
    status.textContent = "Calcolo in corso…";
    try {
      const data = await api("/api/exp09/step", { ...body.values(), condition: off.checked ? "ospite" : condition.value,
        steps, event: isEvent, state });
      state = data.state;
      path.push(...data.z);
      status.textContent = isEvent ? `Evento al giro ${path.length-1}.` : `Avanzamento di ${steps} gir${steps === 1 ? "o" : "i"}.`;
      draw();
    } catch (e) { status.textContent = e.message; }
    finally { rack.inert = false; }
  }
  event.onclick = () => advance(1, true);
  step.onclick = () => advance(1, false);
  more.onclick = () => advance(8, false);
  reset.onclick = () => { state = null; path = [[0, 0, 0]]; status.textContent = ""; draw(); };
  draw();
}

async function labInfo(exp, root, ctx) {
  let alive = true;
  ctx.cleanup.push(() => { alive = false; });
  try {
    const info = await api("/api/laboratorio", { exp: exp.id });
    return alive ? info : null;
  } catch (e) {
    if (alive) root.append(el("div", { role: "alert", text: e.message }));
    return null;
  }
}

async function benchSelf(exp, root, ctx) {
  const info = await labInfo(exp, root, ctx);
  if (!info) return;
  renderClass(exp, { ...exp.tca, n: info.n, I: info.ic + info.id, Ic: info.ic, O: info.o });
  const body = labInputs(80, 23);
  const wire = labSelect("Filo di ritorno", [["diretto", "Diretto"], ["replica", "Replica in fase"],
    ["muto", "Muto"], ["invertito", "Invertito"]]);
  const graft = el("input", { type: "checkbox" });
  graft.disabled = !info.available;
  const log = el("div", { class: "lab-chat", role: "log", "aria-live": "polite" });
  const status = el("div", { class: "muted", role: "status" });
  const text = el("input", { type: "text", autocomplete: "off", placeholder: "Scrivi ad Adam0…", maxlength: 160, "aria-label": "Messaggio" });
  const send = el("button", { class: "primary", text: "Invia" }), reset = el("button", { text: "Riparti" });
  const form = el("form", { class: "lab-form" }, text, send, reset);
  reset.type = "button";
  const probe = el("div", {}), sample = el("div", { class: "row" });
  const next = el("button", { text: "Applica e osserva" });
  const quiet = el("button", { text: "Lascia 16 s di silenzio" });
  const rack = labLayout(root, [
    labPanel("net", "Filo di ritorno", wire, next, quiet,
      el("div", { class: "muted", text: "Scegli la replica e chiedi «Verifica il segnale». Lascia il nucleo in silenzio per vedere se cambia ritmo da solo." })),
    body.panel, labPanel("input", "Memoria del corpo", el("label", {}, graft, " Innesto Qwen adattato"),
      el("div", { class: "muted", text: info.available ? "Chiedi «Ricorda il carico». Scambia i valori e chiedi «Com’era la CPU?»." : "Disponibile dopo make donatore e una ricarica." })),
  ], [
    labPanel("output", "Conversazione · memoria di questa scheda", log, form, sample, status),
    labPanel("probe", "Stato del nucleo dopo il turno", probe,
      el("small", { class: "muted", text: "La rete sceglie le frasi nei pesi. Il controllo del segnale misura un comportamento, senza stabilire se ci sia esperienza soggettiva." })),
  ]);
  let state = null, replay = null, ticks = 0;
  function show(s = {}) {
    probe.replaceChildren(labStats([["Tick", ticks], ["Conferme", `${s.CONFERME || 0}/4`],
      ["Ritorno", !ticks ? "—" : s.VERIFICATO ? "Coerente" : "Incerto"],
      ["Ultima prova", !s.PROVATO ? "—" : s.SEGUITA ? "Seguita" : "Fallita"],
      ["Nome", s.CONOSCO ? "Presente" : "Assente"],
      ["Ricordo CPU", s.REGISTRATO ? s.MCPU.toFixed(2) : "—"], ["Ricordo RAM", s.REGISTRATO ? s.MRAM.toFixed(2) : "—"]]));
  }
  function line(who, msg) {
    log.append(el("div", { class: `chat-${who}` }, el("b", { text: who }), el("span", { text: msg })));
    log.scrollTop = log.scrollHeight;
  }
  function clear() {
    text.value = ""; state = replay = null; ticks = 0;
    log.replaceChildren(); status.textContent = "Ogni messaggio avanza il clock fino al silenzio.";
    line("banco", "Scrivi «Chi sei?» oppure scegli una domanda. Riparti cancella la memoria del dialogo.");
    show();
  }
  async function perform(message, silence = false) {
    const params = { text: message, state, ...body.values(), wire: wire.value, replay, graft: graft.checked, quiet: silence };
    rack.inert = true;
    status.textContent = "Il nucleo sta elaborando il turno…";
    try {
      const r = await api("/api/exp10/turn", params);
      if (message) line("tu", message);
      else line("banco", `${silence ? "Silenzio · " : ""}Ritorno ${params.wire} · CPU ${pct(params.cpu)} · RAM ${pct(params.ram)}`);
      for (const phrase of r.phrases) line("adam0", phrase);
      ticks += 2 * r.steps; state = r.state; replay = r.replay;
      show(r.probe);
      status.textContent = `Ultimo turno · ${r.steps} giri · corpo simulato · innesto ${params.graft ? "attivo" : "assente"}`;
      if (text.value.trim() === message) text.value = "";
    } catch (e) { status.textContent = e.message; }
    finally { rack.inert = false; text.focus({ preventScroll: true }); }
  }
  wire.onchange = () => { replay = null; };
  form.onsubmit = e => { e.preventDefault(); if (text.value.trim()) perform(text.value.trim()); };
  next.onclick = () => perform("");
  quiet.onclick = () => perform("", true);
  reset.onclick = clear;
  for (const msg of ["Chi sei?", "Qual è il tuo PID?", "Come mi chiamo?", "Verifica il segnale", "Fai una prova", "Che cosa hai scoperto?", "Sei cosciente?"])
    sample.append(el("button", { text: msg, onclick: () => perform(msg) }));
  clear();
}

// Banco 11. Il server calcola previsione e misura, la scheda disegna la griglia spazio-tempo.
function benchMeet(exp, root, ctx) {
  const NOMI = "ABCDEFGH";
  const L = labSelect("Lunghezza", [2, 3, 4, 5, 6, 7, 8].map(n => [n, `L = ${n} strati`]));
  const d = el("select", { "aria-label": "Distanza fra gli impulsi" });
  const link = el("select", { "aria-label": "Arco aggiuntivo" });
  const probe = el("select", { "aria-label": "Seconda fase letta" });
  const family = labSelect("Pesi", [["conteggio", "Pesi a conteggio · progettati"], ["lineare", "Casuali lineari"], ["tanh", "Casuali con tanh"]]);
  const again = el("button", { text: "Altri pesi casuali" });
  const stats = el("div"), grid = el("div", { class: "table-wrap meet-table" });
  const status = el("div", { class: "muted", role: "status" });
  let seed = 0, request = 0;
  L.value = "4";
  function options() {
    const n = Number(L.value), keep = [d.value, link.value, probe.value];
    d.replaceChildren(...Array.from({ length: 2 * n }, (_, i) => el("option", { value: i + 1, text: `d = ${i + 1} tick` })));
    const archi = [["", "Nessun arco · anello semplice"]];
    for (let s = 0; s < n; s++) for (let r = 0; r < n; r++)
      if (r !== (s + 1) % n) archi.push([`${s},${r}`, s === r ? `${NOMI[s]} → ${NOMI[r]} · memoria locale` : `${NOMI[s]} → ${NOMI[r]}`]);
    link.replaceChildren(...archi.map(([value, text]) => el("option", { value, text })));
    probe.replaceChildren(el("option", { value: "", text: "Sonda solo su A" }),
      ...Array.from({ length: n - 1 }, (_, i) => el("option", { value: i + 1, text: `Sonda su A e ${NOMI[i + 1]}` })));
    for (const [sel, v] of [[d, keep[0]], [link, keep[1]], [probe, keep[2]]])
      if ([...sel.options].some(o => o.value === v)) sel.value = v;
  }
  async function run() {
    const mine = ++request, n = Number(L.value);
    status.textContent = "Calcolo…";
    try {
      const r = await api("/api/exp11/run", { L: n, d: Number(d.value), family: family.value, seed,
        link: link.value ? link.value.split(",").map(Number) : null, probe: probe.value ? Number(probe.value) : null });
      if (mine !== request) return;
      const fallite = r.rows.filter(x => x.correct !== (x.possible ? 4 : 2)).length;
      const possibili = r.rows.filter(x => x.possible);
      const margine = possibili.length ? Math.min(...possibili.map(x => x.margin)) : null;
      stats.replaceChildren(labStats([["Primo tick previsto", r.first == null ? "mai" : `T* = ${r.first}`],
        ["Periodo del grafo", r.period], ["Smentite", `${fallite} su ${r.rows.length}`],
        ["Margine minimo", margine == null ? "—" : margine.toPrecision(2)]]));
      const testa = el("tr", {}, el("th", { text: "Tick" }), ...Array.from({ length: n }, (_, i) =>
        el("th", { text: NOMI[i], class: r.probe.includes(i) ? "meet-probe" : "" })),
        el("th", { text: "Prevista" }), el("th", { text: "Misurata" }));
      const corpo = r.rows.map(x => el("tr", { class: x.possible ? "meet-ok" : "" }, el("td", { text: x.t }),
        ...Array.from({ length: n }, (_, i) => {
          const a = x.b1.includes(i), b = x.b2.includes(i);
          return el("td", { text: a && b ? "1·2" : a ? "1" : b ? "2" : "",
            class: `${a && b ? "meet-both" : a ? "meet-b1" : b ? "meet-b2" : ""} ${r.probe.includes(i) ? "meet-probe" : ""}` });
        }),
        el("td", { text: x.possible ? "4/4" : "2/4" }),
        el("td", { text: `${x.correct}/4`, class: x.correct !== (x.possible ? 4 : 2) ? "meet-bad" : "" })));
      grid.replaceChildren(el("table", { class: "data-table" }, el("thead", {}, testa), el("tbody", {}, ...corpo)));
      status.textContent = fallite ? "La misura smentisce la previsione." : "La misura conferma la previsione a ogni tick.";
    } catch (e) { if (mine === request) status.textContent = e.message; }
  }
  L.onchange = () => { options(); run(); };
  d.onchange = link.onchange = probe.onchange = family.onchange = run;
  again.onclick = () => { seed++; run(); };
  options();
  labLayout(root, [
    labPanel("tool", "Topologia", L, d, link, probe),
    labPanel("input", "Pesi e lettura", family, again,
      el("small", { class: "muted", text: "La lettura misurata è la migliore funzione deterministica di ciò che legge la sonda, sulle quattro coppie di bit. L’ordine di calcolo cambia a ogni tick." })),
  ], [
    labPanel("probe", "Previsione e misura", stats, status),
    labPanel("net", "Dove può trovarsi ciascun bit · 1 il primo, 2 il secondo", grid,
      el("div", { class: "muted", text: "Le colonne evidenziate sono lette dalla sonda. Nelle righe evidenziate la sonda può dipendere da entrambi i bit." })),
  ]);
  run();
}
