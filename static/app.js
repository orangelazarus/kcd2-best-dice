"use strict";

const STORE_KEY = "kcd2dice.v1";
const MAX_QTY = 6;

const state = {
  dice: [],          // from /api/dice
  byId: {},
  inv: {},           // id -> {on: bool, qty: 1..6}
  goal: "avg",
  target: 4000,
  topN: 20,
  polling: null,
  badges: [],        // from /api/badges
  badgeById: {},
  badge: "",         // badge id to play with ("" = none)
  ownedBadges: null, // {id: count} from the last save import, or null
  ownedDice: null,   // {id: count} from the last save import, or null (not known)
};

const $ = (sel) => document.querySelector(sel);
const el = (tag, cls, text) => {
  const e = document.createElement(tag);
  if (cls) e.className = cls;
  if (text !== undefined) e.textContent = text;
  return e;
};
const pct = (x, digits = 1) => `${(x * 100).toFixed(digits)}%`;

// Parse a response as JSON; turn any error body (JSON or not) into a readable Error.
async function api(r, fallback) {
  let body = null;
  try { body = await r.json(); } catch (_) { /* not JSON */ }
  if (r.ok && body) return body;
  let msg = body && body.detail;
  if (Array.isArray(msg)) msg = msg.map((d) => `${(d.loc || []).slice(1).join(".")}: ${d.msg}`).join("; ");
  throw new Error(msg || `${fallback} (HTTP ${r.status})`);
}
const pts = (x) => Math.round(x).toLocaleString();

// ------------------------------------------------------------ persistence
function load() {
  try {
    const saved = JSON.parse(localStorage.getItem(STORE_KEY) || "{}");
    if (saved.inv) state.inv = saved.inv;
    if (saved.goal) state.goal = saved.goal;
    if (saved.target) state.target = saved.target;
    if (saved.topN) state.topN = saved.topN;
    if (typeof saved.badge === "string") state.badge = saved.badge;
    if (saved.ownedBadges) state.ownedBadges = saved.ownedBadges;
    if (saved.ownedDice) state.ownedDice = saved.ownedDice;
    else if (saved.ownedBadges && saved.inv) {
      // Imported before owned dice were stored: the import ticked exactly the dice
      // Henry carries, so the ticked dice are the best record of what's owned.
      state.ownedDice = {};
      for (const [id, it] of Object.entries(saved.inv)) if (it.on) state.ownedDice[id] = it.qty;
    }
  } catch (_) { /* ignore corrupt storage */ }
}
function save() {
  localStorage.setItem(STORE_KEY, JSON.stringify({
    inv: state.inv, goal: state.goal, target: state.target, topN: state.topN,
    badge: state.badge, ownedBadges: state.ownedBadges, ownedDice: state.ownedDice,
  }));
}

// ------------------------------------------------------------ face bars
function faceBars(die, compact = false) {
  const wrap = el("div", "faces");
  const faces = die.probs.map((p, i) => ({ label: String(i + 1), p, cls: (i === 0 || i === 4) ? "score" : "" }));
  if (die.joker) {
    faces.push({ label: die.joker_kind === "jester" ? "★" : "☠", p: die.joker_prob, cls: "joker" });
  }
  const max = Math.max(...faces.map((f) => f.p), 1e-9);
  for (const f of faces) {
    const c = el("div", `face ${f.cls}`);
    c.title = `${f.label}: ${pct(f.p)}`;
    if (!compact) c.append(el("span", "p", f.p > 0 ? Math.round(f.p * 100) : "0"));
    const b = el("div", "b");
    b.style.height = `${Math.max(2, (f.p / max) * (compact ? 30 : 36))}px`;
    c.append(b, el("span", "l", f.label));
    wrap.append(c);
  }
  return wrap;
}

function badgesFor(die) {
  const out = [];
  if (die.joker) {
    const b = el("span", "badge", die.joker_kind === "jester" ? "Joker (Jimbo)" : "Joker (devil)");
    b.title = die.note || "";
    out.push(b);
  }
  return out;
}

// ------------------------------------------------------------ inventory grid
function renderGrid() {
  const grid = $("#dice-grid");
  const tpl = $("#die-card-tpl");
  grid.textContent = "";
  for (const die of state.dice) {
    const node = tpl.content.firstElementChild.cloneNode(true);
    node.dataset.id = die.id;
    node.querySelector(".die-name").textContent = die.name;
    node.querySelector(".badges").append(...badgesFor(die));
    node.querySelector(".faces").replaceWith(faceBars(die));
    const cb = node.querySelector(".die-check input");
    const qty = node.querySelector(".qty input");
    cb.addEventListener("change", () => { state.inv[die.id].on = cb.checked; sync(); });
    qty.addEventListener("change", () => setQty(die.id, parseInt(qty.value, 10)));
    node.querySelectorAll(".qty-btn").forEach((btn) =>
      btn.addEventListener("click", () => setQty(die.id, state.inv[die.id].qty + parseInt(btn.dataset.d, 10))));
    grid.append(node);
  }
  sync();
}

// "Show owned only" works once the owned dice are known (a save import, now or
// remembered from before). Then it's on by default; until then it's disabled.
function ownedToggle(turnOn) {
  const box = $("#only-owned");
  const known = state.ownedDice !== null;
  box.disabled = !known;
  box.closest("label").title = known ? "" : "Import a save to see which dice you own.";
  if (!known) box.checked = false;
  else if (turnOn) box.checked = true;
}

function setQty(id, q) {
  if (!Number.isFinite(q)) q = MAX_QTY;
  state.inv[id].qty = Math.min(MAX_QTY, Math.max(1, q));
  sync();
}

function sync() {
  const search = $("#search").value.trim().toLowerCase();
  const known = state.ownedDice !== null;
  const onlyOwned = known && $("#only-owned").checked;
  let types = 0, total = 0;
  for (const card of document.querySelectorAll(".die-card")) {
    const id = card.dataset.id;
    const it = state.inv[id];
    card.classList.toggle("on", it.on);
    card.classList.toggle("off", !it.on);
    card.querySelector(".die-check input").checked = it.on;
    card.querySelector(".qty input").value = it.qty;
    const name = state.byId[id].name.toLowerCase();
    const owned = known && !!state.ownedDice[id];
    card.style.order = known && !owned ? "1" : "0";  // owned dice first
    card.hidden = (search && !name.includes(search)) || (onlyOwned && !owned);
    if (it.on) { types += 1; total += it.qty; }
  }
  $("#inv-summary").textContent =
    `${types} of ${state.dice.length} dice ticked · ${total} dice in total` +
    (total < 6 ? " · you need at least 6" : "");
  save();
}

// ------------------------------------------------------------ results
function renderResults(res) {
  const box = $("#results");
  box.textContent = "";
  const meta = $("#result-meta");
  meta.textContent = "";
  const tag = el("span", "tag", res.exact ? "Exact ranking" : "Best found");
  meta.append(tag, document.createTextNode(
    res.exact
      ? ` · all ${res.total_sets.toLocaleString()} possible sets solved in ${res.seconds}s`
      : ` · ${res.evaluated.toLocaleString()} of ${res.total_sets.toLocaleString()} possible sets solved in ${res.seconds}s (screen → full search of the best dice → one-die swaps)`));

  if (res.target !== state.target) { state.target = res.target; $("#target").value = res.target; save(); }
  const badge = res.badge;
  if (badge) {
    const line = el("p", "badge-line");
    line.append(el("strong", "", badge.name), document.createTextNode(` · ${badge.effect}. `));
    if (badge.type === "passive") {
      line.append(document.createTextNode("Exact: the search scores every set with this badge."));
    } else if (badge.type === "headstart") {
      const h = res.results[0] && res.results[0].badge;
      line.append(document.createTextNode(res.goal === "reach" && h
        ? `Ranked by the chance to make the remaining ${pts(h.remaining)} points in one turn.`
        : "Exact amount from the game's code. It doesn't change which dice are best for the average; the last column adds it over a game."));
    } else if (badge.type === "charge") {
      line.append(document.createTextNode(res.exact
        ? "Every possible set was solved with the badge."
        : "Searched without the badge, then the most promising sets and their one-die swaps were solved with it, so this is the best found, not guaranteed."));
    } else {
      line.append(document.createTextNode("This badge isn't modelled, so results are without it."));
    }
    meta.append(line);
  }

  if (!res.results.length) { box.append(el("p", "empty", "No sets found.")); return; }

  const reach = res.goal === "reach";
  const passive = badge && badge.type === "passive";
  const hs = badge && badge.type === "headstart";
  const charge = badge && (badge.type === "charge" || hs);
  const table = el("table", "res");
  const head = el("tr");
  const cols = ["#", "Set", `Avg / turn`, `Reach ${pts(res.target)}`, "Bust 1st throw"];
  if (passive) cols.push("Badge gain");
  if (charge) cols.push(reach ? (hs ? "Reach, with head start" : "Reach, badge this turn") : "With badge ≈");
  cols.forEach((c) => head.append(el("th", "", c)));
  head.children[2].title = `Expected points banked per turn, counting up to ${pts(res.target)}` +
    (passive ? ", with the badge" : "");
  head.children[3].title = `Chance of banking ${pts(res.target)}+ in one turn` + (passive ? ", with the badge" : "");
  head.children[4].title = "Chance that the very first throw of six dice scores nothing";
  if (passive) head.children[5].title = "How much the badge adds per turn to this set";
  if (charge) {
    head.children[5].title = reach
      ? (hs ? "Chance of making the rest of the target in one turn, after the head start"
              : "Chance of reaching the target in one turn with one use of the badge available")
      : "Estimated average per turn over a game with the badge (see How it works)";
  }
  const thead = el("thead"); thead.append(head);
  const tbody = el("tbody");
  table.append(thead, tbody);

  res.results.forEach((r, i) => {
    const tr = el("tr", "main" + (i === 0 ? " first" : ""));
    tr.append(el("td", "rank", String(i + 1)));
    const setTd = el("td", "set");
    const chips = el("div", "chips");
    for (const d of r.dice) {
      const c = el("span", "chip");
      c.append(el("b", "", `${d.count}×`), document.createTextNode(` ${d.name}`));
      if (d.same_odds) {
        c.title = `Same odds, interchangeable: ${d.same_odds.join(", ")}`;
        c.append(el("span", "alt", ` (or ${d.same_odds.length === 1 ? d.same_odds[0] : `${d.same_odds.length} others`})`));
      }
      chips.append(c);
    }
    setTd.append(chips);
    tr.append(setTd);
    tr.append(el("td", reach || charge ? "" : "primary-col", pts(r.avg_points)));
    tr.append(el("td", reach && !charge ? "primary-col" : "", pct(r.p_reach)));
    tr.append(el("td", "", pct(r.p_bust_first, 2)));
    if (passive) {
      const g = r.badge.gain_per_turn;
      tr.append(el("td", "", reach ? `+${(g * 100).toFixed(1)} pts` : `+${pts(g)}`));
    }
    if (charge) tr.append(el("td", "primary-col", reach ? pct(r.badge.with) : pts(r.badge.effective_avg)));
    tbody.append(tr);

    const detail = el("tr", "detail");
    detail.hidden = true;
    const td = el("td");
    td.colSpan = cols.length;
    const grid = el("div", "detail-grid");
    for (const d of r.dice) {
      const die = state.byId[d.id];
      const box2 = el("div", "detail-die");
      box2.append(el("div", "", `${d.count}× ${die.name}`), faceBars(die, true));
      grid.append(box2);
    }
    td.append(grid);
    if (r.badge) td.append(badgeSummary(r.badge, res));
    td.append(compareBox(r, res));
    detail.append(td);
    tbody.append(detail);
    tr.addEventListener("click", () => { detail.hidden = !detail.hidden; });
  });
  box.append(table);
}

function badgeSummary(b, res) {
  const badge = state.badgeById[b.id];
  const p = el("p", "badge-line");
  const reach = res.goal === "reach";
  let text;
  if (b.type === "headstart") {
    text = reach
      ? `${badge.name}: you start on ${pts(b.points)}, so one turn needs ${pts(b.remaining)}: ` +
        `${pct(b.without)} → ${pct(b.with)}.`
      : `${badge.name}: you start on ${pts(b.points)} points. A game to ${pts(res.target)} takes ≈${b.turns.toFixed(1)} ` +
        `turns from zero, so that's worth ≈${pts(b.effective_avg)} per turn.`;
  } else if (b.type === "passive") {
    text = reach
      ? `${badge.name}: ${pct(b.without)} → ${pct(b.with)} chance to reach ${pts(res.target)} in a turn.`
      : `${badge.name}: ${pts(b.without)} → ${pts(b.with)} per turn (+${pts(b.gain_per_turn)}).`;
  } else if (reach) {
    text = `${badge.name}: with one use available, the chance to reach ${pts(res.target)} in a turn goes ` +
      `${pct(b.without)} → ${pct(b.with)}.`;
  } else {
    text = `${badge.name}: having a use available is worth +${pts(b.per_use)} points in a turn, and the turn ` +
      `spends it ${pct(b.spend_chance, 0)} of the time (an unspent use carries over). A game to ${pts(res.target)} ` +
      `takes ≈${b.turns.toFixed(1)} turns, ≈${b.turns_with_use.toFixed(1)} of them with a use available ` +
      `(${b.uses} use${b.uses > 1 ? "s" : ""}): ≈+${pts(b.game_gain)} per game, ≈${pts(b.effective_avg)} per turn.`;
  }
  p.textContent = text;
  return p;
}

function candidateBadges() {
  // Owned badges if a save was imported, otherwise every badge.
  if (state.ownedBadges && Object.keys(state.ownedBadges).length) {
    return state.badges.filter((b) => state.ownedBadges[b.id]);
  }
  return state.badges;
}

function compareBox(r, res) {
  const wrap = el("div", "badge-cmp");
  const owned = state.ownedBadges && Object.keys(state.ownedBadges).length;
  const btn = el("button", "ghost small", owned ? "Compare my badges with this set" : "Compare all badges with this set");
  btn.type = "button";
  btn.addEventListener("click", async (ev) => {
    ev.stopPropagation();
    btn.disabled = true;
    const status = el("p", "badge-note", "Solving…");
    wrap.replaceChildren(status);
    try {
      const dice = r.dice.flatMap((d) => Array(d.count).fill(d.id));
      const resp = await fetch("api/badge-effects", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ dice, goal: res.goal, target: res.target, badges: candidateBadges().map((b) => b.id) }),
      });
      const body = await api(resp, "Request failed");
      const out = await pollJob(body.job_id, (f, msg) => { status.textContent = `${msg} (${Math.round(f * 100)}%)`; });
      wrap.replaceChildren(badgeTable(out, res));
    } catch (e) {
      wrap.replaceChildren(el("p", "error", e.message));
    }
  });
  wrap.addEventListener("click", (ev) => ev.stopPropagation());
  wrap.append(btn);
  return wrap;
}

function badgeTable(out, res) {
  const reach = res.goal === "reach";
  const t = el("table");
  const h = el("tr");
  const cols = reach
    ? ["Badge", "Effect", "Reach in a turn"]
    : ["Badge", "Effect", "Per use / turn", "Avg / turn over a game"];
  cols.forEach((c, i) => h.append(el("th", i >= 2 ? "num" : "", c)));
  const thead = el("thead"); thead.append(h);
  const tb = el("tbody");
  for (const row of out.rows) {
    const b = row.badge;
    const tr = el("tr", row.type === "none" ? "unmodelled" : "");
    const name = el("td");
    name.append(el("div", "", b.name), el("span", "tier", b.tier));
    tr.append(name, el("td", "", b.effect));
    if (row.type === "none") {
      const td = el("td", "num", "not modelled");
      td.colSpan = cols.length - 2;
      tr.append(td);
    } else if (reach) {
      tr.append(el("td", "num", `${pct(row.without)} → ${pct(row.with)}`));
    } else {
      const per = row.type === "passive" ? `+${pts(row.gain_per_turn)} every turn`
        : row.type === "headstart" ? `+${pts(row.points)} at the start`
        : `+${pts(row.per_use)} a turn × ≈${row.turns_with_use.toFixed(1)}`;
      tr.append(el("td", "num", per), el("td", "num", `${pts(row.effective_avg)}`));
    }
    tb.append(tr);
  }
  t.append(thead, tb);
  const note = el("p", "badge-note", reach
    ? "Limited-use badges: chance with one use available this turn. Always-on badges apply to every turn. Headstart: chance to make the rest of the target in one turn."
    : `Without a badge this set averages ${pts(out.set.avg_points)} per turn. Limited-use badges are estimates: the value of having a use available in a turn, times the expected number of turns (out of those needed to reach ${pts(res.target)}) that still have a use.`);
  const frag = document.createDocumentFragment();
  frag.append(t, note);
  return frag;
}

function showError(msg) {
  const e = $("#error");
  e.textContent = msg || "";
  e.hidden = !msg;
}

function setProgress(f, msg) {
  $("#progress").hidden = false;
  $("#progress-fill").style.width = `${Math.round(f * 100)}%`;
  $("#progress-msg").textContent = msg;
}

async function run() {
  showError("");
  const inventory = {};
  for (const [id, it] of Object.entries(state.inv)) if (it.on) inventory[id] = it.qty;
  const total = Object.values(inventory).reduce((a, b) => a + b, 0);
  if (total < 6) { showError("Tick at least 6 dice in total."); return; }
  state.target = parseInt($("#target").value, 10) || 4000;
  save();

  const btn = $("#btn-run");
  btn.disabled = true;
  $("#results-panel").hidden = false;  // hidden until the first search
  setProgress(0, "Starting…");
  try {
    const r = await fetch("api/optimize", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ inventory, goal: state.goal, target: state.target, top_n: state.topN,
        badge: state.badge || null }),
    });
    const body = await api(r, "Request failed");
    renderResults(await pollJob(body.job_id, setProgress));
  } catch (e) {
    showError(e.message);
    if (!$("#results").childElementCount) $("#results-panel").hidden = true;  // nothing to show yet
  } finally {
    btn.disabled = false;
    $("#progress").hidden = true;
  }
}

async function pollJob(jobId, onProgress) {
  for (;;) {
    const r = await fetch(`api/jobs/${jobId}`);
    const job = await api(r, "Lost the job");
    onProgress(job.progress, job.message);
    if (job.status === "done") return job.result;
    if (job.status === "error") throw new Error(job.error);
    await new Promise((res) => setTimeout(res, 350));
  }
}

// ------------------------------------------------------------ badge picker
function renderBadgePicker() {
  const sel = $("#badge");
  sel.textContent = "";
  sel.append(new Option("No badge", ""));
  const owned = state.ownedBadges || {};
  const hasImport = state.ownedBadges !== null;
  const groups = hasImport
    ? [["Your badges", (b) => owned[b.id] && b.type !== "none"],
       ["Badges you don't carry", (b) => !owned[b.id] && b.type !== "none"],
       ["Not modelled", (b) => b.type === "none"]]
    : [["Badges", (b) => b.type !== "none"], ["Not modelled", (b) => b.type === "none"]];
  for (const [label, test] of groups) {
    const items = state.badges.filter(test);
    if (!items.length) continue;
    const og = document.createElement("optgroup");
    og.label = label;
    for (const b of items) {
      const tierWord = b.tier[0].toUpperCase() + b.tier.slice(1);
      const text = b.name.toLowerCase().includes(b.tier) ? b.name : `${b.name} (${tierWord})`;
      const o = new Option(owned[b.id] > 1 ? `${text} ×${owned[b.id]}` : text, b.id);
      o.disabled = b.type === "none";
      og.append(o);
    }
    sel.append(og);
  }
  if (!state.badgeById[state.badge] || state.badgeById[state.badge].type === "none") state.badge = "";
  sel.value = state.badge;
  badgeNote();
  renderBadgeList();
}

// ------------------------------------------------------------ badge dropdown
// The hidden <select id="badge"> holds the value; this list mirrors it, adding a
// Tin / Silver / Gold level inside each section, which a native select can't nest.
const TIERS = ["tin", "silver", "gold"];
const dd = { open: false, active: -1 };

function renderBadgeList() {
  const sel = $("#badge");
  const list = $("#badge-list");
  list.textContent = "";
  let n = 0;
  const option = (o, cls) => {
    const li = el("li", "dd-opt " + cls, o.text);
    li.id = `badge-opt-${n++}`;
    li.setAttribute("role", "option");
    li.dataset.value = o.value;
    li.setAttribute("aria-selected", String(o.value === sel.value));
    if (o.disabled) li.setAttribute("aria-disabled", "true");
    return li;
  };
  for (const child of sel.children) {
    if (child.tagName === "OPTION") { list.append(option(child, "top")); continue; }
    const group = el("li", "dd-group");
    group.setAttribute("role", "group");
    const head = el("div", "dd-section", child.label);
    head.id = `badge-sec-${n++}`;
    group.setAttribute("aria-labelledby", head.id);
    const ul = el("ul");
    ul.setAttribute("role", "presentation");
    for (const tier of TIERS) {
      const opts = [...child.children].filter((o) => state.badgeById[o.value]?.tier === tier);
      if (!opts.length) continue;
      const th = el("li", `dd-tier tier-${tier}`, tier[0].toUpperCase() + tier.slice(1));
      th.setAttribute("role", "presentation");
      ul.append(th, ...opts.map((o) => option(o, "nested")));
    }
    group.append(head, ul);
    list.append(group);
  }
  const current = sel.options[sel.selectedIndex];
  $("#badge-btn .dd-value").textContent = current ? current.text : "No badge";
}

const ddItems = () => [...$("#badge-list").querySelectorAll('.dd-opt:not([aria-disabled="true"])')];

function ddSetActive(i) {
  const items = ddItems();
  if (!items.length) return;
  dd.active = Math.max(0, Math.min(items.length - 1, i));
  items.forEach((li, k) => li.classList.toggle("active", k === dd.active));
  const li = items[dd.active];
  $("#badge-list").setAttribute("aria-activedescendant", li.id);
  li.scrollIntoView({ block: "nearest" });
}

function ddOpen() {
  const btn = $("#badge-btn"), list = $("#badge-list");
  list.hidden = false;
  // Fixed position: the side panel scrolls, and would clip an absolutely placed list.
  const r = btn.getBoundingClientRect();
  const below = window.innerHeight - r.bottom - 8, above = r.top - 8;
  const up = below < 220 && above > below;
  list.style.left = `${r.left}px`;
  list.style.width = `${r.width}px`;
  list.style.maxHeight = `${Math.min(420, up ? above : below)}px`;
  list.style.top = up ? "" : `${r.bottom + 4}px`;
  list.style.bottom = up ? `${window.innerHeight - r.top + 4}px` : "";
  btn.setAttribute("aria-expanded", "true");
  dd.open = true;
  const items = ddItems();
  ddSetActive(Math.max(0, items.findIndex((li) => li.dataset.value === $("#badge").value)));
  list.focus();
}

function ddClose(refocus) {
  if (!dd.open) return;
  dd.open = false;
  $("#badge-list").hidden = true;
  $("#badge-btn").setAttribute("aria-expanded", "false");
  if (refocus) $("#badge-btn").focus();
}

function ddChoose(li) {
  if (!li || li.getAttribute("aria-disabled") === "true") return;
  const sel = $("#badge");
  if (sel.value !== li.dataset.value) {
    sel.value = li.dataset.value;
    sel.dispatchEvent(new Event("change"));
  }
  renderBadgeList();
  ddClose(true);
}

function initBadgeDropdown() {
  const btn = $("#badge-btn"), list = $("#badge-list");
  btn.addEventListener("click", () => (dd.open ? ddClose(true) : ddOpen()));
  btn.addEventListener("keydown", (e) => {
    if (["ArrowDown", "ArrowUp", "Enter", " "].includes(e.key)) { e.preventDefault(); ddOpen(); }
  });
  list.addEventListener("keydown", (e) => {
    const items = ddItems();
    const keys = {
      ArrowDown: () => ddSetActive(dd.active + 1), ArrowUp: () => ddSetActive(dd.active - 1),
      Home: () => ddSetActive(0), End: () => ddSetActive(items.length - 1),
      PageDown: () => ddSetActive(dd.active + 8), PageUp: () => ddSetActive(dd.active - 8),
      Enter: () => ddChoose(items[dd.active]), " ": () => ddChoose(items[dd.active]),
      Escape: () => ddClose(true),
    };
    if (keys[e.key]) { e.preventDefault(); keys[e.key](); return; }
    if (e.key === "Tab") { ddClose(false); return; }
    if (e.key.length === 1 && /\S/.test(e.key)) {  // jump to the next badge starting with that letter
      const k = e.key.toLowerCase();
      const order = items.map((_, j) => (dd.active + 1 + j) % items.length);
      const hit = order.find((j) => items[j].textContent.trim().toLowerCase().startsWith(k));
      if (hit !== undefined) ddSetActive(hit);
    }
  });
  list.addEventListener("mousemove", (e) => {
    const li = e.target.closest(".dd-opt");
    const i = ddItems().indexOf(li);
    if (i >= 0 && i !== dd.active) ddSetActive(i);
  });
  list.addEventListener("click", (e) => ddChoose(e.target.closest(".dd-opt")));
  document.addEventListener("pointerdown", (e) => { if (dd.open && !$("#badge-dd").contains(e.target)) ddClose(false); });
  window.addEventListener("resize", () => ddClose(false));
  document.addEventListener("scroll", (e) => { if (dd.open && e.target !== list) ddClose(false); }, true);
}

function badgeNote() {
  const b = state.badgeById[state.badge];
  const note = $("#badge-note");
  if (!b) { note.textContent = "Optional. One badge per game, as in the game."; return; }
  note.textContent = `${b.effect}.` + (b.type === "charge" ? " Estimated per game; see How it works." : "");
  if (b.source) note.title = b.source;
}

// ------------------------------------------------------------ init
async function init() {
  load();
  const [r, rb] = await Promise.all([fetch("api/dice"), fetch("api/badges")]);
  const data = await r.json();
  state.badges = (await rb.json()).badges;
  for (const b of state.badges) state.badgeById[b.id] = b;
  state.dice = data.dice;
  // A die missing from the saved inventory is new to the catalogue (a game patch).
  // First visit, or everything still ticked: tick it like the rest. If some dice are
  // unticked (a save import or edits by hand), the list is the player's real
  // inventory, so a new die starts unticked rather than as 6 they don't own.
  const curated = Object.values(state.inv).some((it) => !it.on);
  for (const d of state.dice) {
    state.byId[d.id] = d;
    if (!state.inv[d.id]) state.inv[d.id] = { on: !curated, qty: MAX_QTY };
  }
  for (const id of Object.keys(state.inv)) if (!state.byId[id]) delete state.inv[id];
  // Owned dice known (a save imported now or on an earlier visit): dice Henry
  // doesn't carry start unticked on every load.
  if (state.ownedDice) {
    for (const [id, it] of Object.entries(state.inv)) if (!state.ownedDice[id]) it.on = false;
  }

  const note = $("#data-note");
  note.textContent = `Dice odds from the KCD2 ${data.game_version} game files via `;
  const a = el("a", "", "kcd2db.com");
  a.href = "https://kcd2db.com/dice/"; a.target = "_blank"; a.rel = "noopener";
  note.append(a, document.createTextNode(" (fan site)."));

  document.querySelectorAll('input[name="goal"]').forEach((radio) => {
    radio.checked = radio.value === state.goal;
    radio.addEventListener("change", () => { state.goal = radio.value; save(); });
  });
  $("#target").value = state.target;
  $("#target").addEventListener("change", () => { state.target = parseInt($("#target").value, 10) || 4000; save(); });
  renderBadgePicker();
  initBadgeDropdown();
  $("#badge").addEventListener("change", () => { state.badge = $("#badge").value; badgeNote(); save(); });
  $("#top-n").value = String(state.topN);
  $("#top-n").addEventListener("change", () => { state.topN = parseInt($("#top-n").value, 10); save(); });

  ownedToggle(true);
  $("#search").addEventListener("input", sync);
  $("#only-owned").addEventListener("change", sync);
  // Only the dice on screen: "Show owned only" and the search box hide the rest.
  const tickVisible = (on) => {
    for (const card of document.querySelectorAll(".die-card")) {
      if (!card.hidden) state.inv[card.dataset.id].on = on;
    }
    sync();
  };
  $("#btn-all").addEventListener("click", () => tickVisible(true));
  $("#btn-none").addEventListener("click", () => tickVisible(false));
  $("#btn-reset").addEventListener("click", () => {
    Object.values(state.inv).forEach((it) => { it.on = true; it.qty = MAX_QTY; }); sync();
  });
  $("#btn-run").addEventListener("click", run);
  $("#btn-import").addEventListener("click", () => $("#save-file").click());
  $("#save-file").addEventListener("change", (ev) => {
    const file = ev.target.files[0];
    ev.target.value = "";
    if (file) importSave(file);
  });

  renderGrid();
}

// ------------------------------------------------------------ save import
function importStatus(cls, parts) {
  const p = $("#import-status");
  p.className = `import-help ${cls}`;
  p.textContent = "";
  for (const part of parts) {
    p.append(typeof part === "string" ? document.createTextNode(part) : part);
  }
}

async function importSave(file) {
  const btn = $("#btn-import");
  btn.disabled = true;
  importStatus("", [`Reading ${file.name}…`]);
  try {
    const r = await fetch("api/import-save", {
      method: "POST",
      headers: { "Content-Type": "application/octet-stream" },
      body: file,
    });
    const body = await api(r, "Import failed");

    for (const it of Object.values(state.inv)) it.on = false;
    for (const d of body.dice) {
      if (!state.inv[d.id]) continue;
      state.inv[d.id].on = true;
      state.inv[d.id].qty = Math.min(MAX_QTY, d.count);
    }
    state.ownedDice = {};
    for (const d of body.dice) if (state.inv[d.id]) state.ownedDice[d.id] = d.count;
    ownedToggle(true);
    sync();
    state.ownedBadges = {};
    for (const b of body.badges || []) state.ownedBadges[b.id] = b.count;
    renderBadgePicker();
    save();

    const info = body.info || {};
    const where = [info.saved_at, info.location].filter(Boolean).join(", ");
    const strong = el("strong", "", `${body.total} dice (${body.dice.length} kinds)`);
    const nBadges = (body.badges || []).reduce((a, b) => a + b.count, 0);
    const parts = [`Imported `, strong, ` and `, el("strong", "", `${nBadges} badge${nBadges === 1 ? "" : "s"}`),
      ` from ${file.name}${where ? ` (${where})` : ""}.`];
    if (body.dice.some((d) => d.count > MAX_QTY)) parts.push(" Counts above 6 are capped at 6.");
    if (body.total < 6) parts.push(" That's fewer than 6 dice, so add more by hand to run a search.");
    parts.push(" Only what Henry carries is read, not the stash or your horse. Your badges are listed first under Badge you'll play with. Adjust the dice below if needed.");
    importStatus("ok", parts);
  } catch (e) {
    importStatus("err", [`Couldn't import ${file.name}: ${e.message}`]);
  } finally {
    btn.disabled = false;
  }
}

init().catch((e) => showError(`Could not load the dice list: ${e.message}`));
