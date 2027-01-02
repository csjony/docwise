// Docwise demo: the handbook open beside the answer. Searches the index CI built, in the browser. Queries are embedded
// with a JavaScript copy of docwise.embeddings.HashEmbedding (BLAKE2b hashing of
// word unigrams and bigrams); chunk vectors are the ones LlamaIndex stored.
import { blake2b } from "./blake2b.mjs";

const $ = (id) => document.getElementById(id);
const esc = (s) => String(s ?? "").replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" })[c]);
const data = await (await fetch("data.json")).json();
// Answers to the sample questions, recorded in CI by a small open model through the agent (optional).
const recorded = await fetch("answers.json").then((r) => (r.ok ? r.json() : null)).catch(() => null);
const recordedFor = new Map((recorded?.answers ?? []).map((a) => [a.question, a]));
const STOP = new Set(data.stop);
const DIM = BigInt(data.dim);

// The same word forms as docwise.embeddings.stem.
function stem(word) {
  let w = data.forms[word] ?? word;
  if (w.length > 4 && w.endsWith("ies")) w = `${w.slice(0, -3)}y`;
  else if (w.length > 3 && w.endsWith("s") && !w.endsWith("ss")) w = w.slice(0, -1);
  if (w.length > 5 && w.endsWith("ing")) w = w.slice(0, -3);
  else if (w.length > 4 && w.endsWith("ed") && !w.endsWith("eed")) w = w.slice(0, -2);
  return w.length > 3 && w.endsWith("e") ? w.slice(0, -1) : w;
}
const tokens = (text) => (text.toLowerCase().match(/[a-z0-9]+/g) || []).filter((w) => !STOP.has(w)).map(stem);
function embed(text) {
  const vec = new Float64Array(data.dim);
  const toks = tokens(text);
  const grams = [...toks, ...toks.slice(1).map((b, i) => `${toks[i]}_${b}`)];
  for (const g of grams) {
    const d = blake2b(new TextEncoder().encode(g), undefined, 8);
    let h = 0n;
    for (const byte of d) h = (h << 8n) | BigInt(byte);
    vec[Number(h % DIM)] += (h >> 63n) & 1n ? 1 : -1;
  }
  const norm = Math.sqrt(vec.reduce((a, v) => a + v * v, 0)) || 1;
  return vec.map((v) => v / norm);
}

// Chunk vectors, dense, and their norms (cosine similarity, as LlamaIndex's simple vector store).
const chunks = data.chunks.map((c) => {
  const v = new Float64Array(data.dim);
  c.vec.forEach(([i, x]) => (v[i] = x));
  return { ...c, v, norm: Math.sqrt(v.reduce((a, x) => a + x * x, 0)) || 1 };
});
const byId = new Map(chunks.map((c) => [c.id, c]));

function search(q, k = data.top_k) {
  const qv = embed(q);
  const qn = Math.sqrt(qv.reduce((a, x) => a + x * x, 0)) || 1;
  return chunks
    .map((c) => {
      let dot = 0;
      for (const [i] of c.vec) dot += qv[i] * c.v[i];
      return { c, score: dot / (qn * c.norm) };
    })
    // Exact ties keep the larger id, as LlamaIndex's heap does.
    .sort((a, b) => b.score - a.score || (a.c.id < b.c.id ? 1 : -1))
    .slice(0, k);
}

const passages = (hits) => hits.map((h, i) => `[${i + 1}] (${h.c.source})\n${h.c.text}`).join("\n\n");
const fill = (tpl, values) => tpl.replace(/\{(\w+)\}/g, (m, k) => (k in values ? values[k] : m));

const say = (n) => ["No", "One", "Two", "Three", "Four", "Five"][n] ?? n;
const titleOf = (name) => (data.docs[name].match(/^#\s+(.+)$/m) || [, name])[1];
const SHORT = { "deploys.md": "Deploys", "expenses.md": "Expenses", "incidents.md": "Incidents", "leave.md": "Leave", "oncall.md": "On call", "security.md": "Security" };
const FILES = Object.keys(data.docs);

/* ---- the page ---- */
// Lines of a passage that matter for this question or answer: the ones sharing the most words with it.
function telling(text, about) {
  const words = new Set(tokens(about));
  const lines = text.split("\n").filter((l) => l.trim() && !l.startsWith("#"));
  const scored = lines.map((l) => [l, new Set(tokens(l).filter((w) => words.has(w))).size]);
  const top = Math.max(...scored.map(([, n]) => n), 0);
  return top ? scored.filter(([, n]) => n >= Math.max(1, top * 0.75)).map(([l]) => l) : [];
}
let marks = []; // [{ n, source, lines }]
function openPage(name, { jump = false } = {}) {
  for (const b of $("tabs").children) {
    const on = b.dataset.doc === name;
    b.setAttribute("aria-selected", String(on));
    b.tabIndex = on ? 0 : -1;
    b.classList.toggle("cited", marks.some((m) => m.source === b.dataset.doc));
  }
  const here = marks.filter((m) => m.source === name);
  $("page").setAttribute("aria-label", titleOf(name));
  $("page").innerHTML = data.docs[name].split("\n").map((l) => {
    const h = l.match(/^(#{1,6})\s+(.*)$/);
    if (h) return h[1].length === 1 ? `<h2>${esc(h[2])}</h2>` : `<h3>${esc(h[2])}</h3>`;
    if (!l.trim()) return "";
    const m = here.find((x) => x.lines.includes(l));
    return m ? `<p class="hit"><mark>${esc(l)}</mark>${m.n ? `<span class="n" aria-label="Source ${m.n}">${m.n}</span>` : ""}</p>` : `<p>${esc(l)}</p>`;
  }).join("") + `<p class="folio">${esc(name)}</p>`;
  const row = $("tabs"), tab = row.querySelector('[aria-selected="true"]');
  if (row.scrollWidth > row.clientWidth) row.scrollTo({ left: tab.offsetLeft - row.offsetLeft - 40 });
  if (jump) $("page").querySelector(".hit")?.scrollIntoView({ block: "center", behavior: "smooth" });
}
$("tabs").innerHTML = FILES.map((f) => `<button type="button" role="tab" data-doc="${esc(f)}" aria-controls="page" aria-selected="false">${esc(SHORT[f] ?? titleOf(f))}</button>`).join("");
$("tabs").addEventListener("click", (e) => { const b = e.target.closest("[data-doc]"); if (b) openPage(b.dataset.doc); });
$("tabs").addEventListener("keydown", (e) => {
  const at = FILES.indexOf(document.activeElement.dataset.doc), to = { ArrowDown: at + 1, ArrowRight: at + 1, ArrowUp: at - 1, ArrowLeft: at - 1 }[e.key];
  if (FILES[to]) { e.preventDefault(); openPage(FILES[to]); $("tabs").children[to].focus(); }
});

/* ---- a question ---- */
function run(q) {
  q = q.trim();
  if (!q) return;
  $("q").value = q;
  const hits = search(q), found = hits.filter((h) => h.score > 1e-6);
  const a = recordedFor.get(q);
  if (a) fromAgent(a, found); else fromSearch(q, found);
  suggest(q);
  $("p-grade").textContent = fill(data.prompts.grade, { question: q, passages: passages(hits), schema: data.schemas.grade });
  $("p-answer").textContent = fill(data.prompts.answer, { strict: "", question: q, passages: passages(found.length ? found : hits.slice(0, 1)), schema: data.schemas.answer });
  document.body.dataset.asked = q;
}

// An answer the agent wrote in CI, with what it did on the way.
function fromAgent(a, found) {
  const answered = a.outcome === "answered";
  marks = a.citations.map((c) => ({ n: c.n, source: c.source, lines: telling(c.text ?? "", a.answer) }));
  const cited = new Set(a.citations.map((c) => c.n));
  let text = a.answer.replace(/\s*\[(\d+)\]/g, (m, n) => (cited.has(+n) ? m : ""));
  if (answered && !/\[\d+\]/.test(text)) text += ` ${a.citations.map((c) => `[${c.n}]`).join("")}`;
  const body = esc(text).replace(/\s*\[(\d+)\]/g, (m, n) => `<button type="button" class="cite" data-n="${n}" aria-label="Show source ${n} on the page">${n}</button>`);
  const draft = [...a.steps].reverse().find((s) => s.step === "Answer");
  const steps = a.steps.map((s, i) => {
    if (s.step === "SearchQuery") return `Searched the handbook for “${esc(s.query)}”.`;
    if (s.step === "Relevance") return s.relevant.length ? `Found ${a.found} passages and kept ${s.relevant.length === 1 ? "the one that answers it" : `the ${s.relevant.length} that help`}.` : "Found passages that share words with it, but none that answers it.";
    if (s.step === "Answer") return i && a.steps.slice(0, i).some((x) => x.step === "Answer") ? "Wrote it again, more strictly." : "Wrote an answer from that alone.";
    if (s.step === "Verdict") return `The quote had left words out, so it read the whole sentence again: ${s.supported ? "it does say so" : "it doesn't say so"}.`;
    const quoted = s.claims.filter((c) => c.supported && c.quote);
    return quoted.length === s.claims.length && s.claims.length
      ? `Checked ${s.claims.length === 1 ? "the claim" : `all ${s.claims.length} claims`} against a sentence in the handbook.`
      : "Checked it, and couldn't match a claim to a sentence in the handbook.";
  });
  $("answer").innerHTML = `<div class="reply ${answered ? "" : "none"}">
      <p class="text">${answered ? body : draft ? "I couldn't back this up well enough, so I won't answer it." : "The handbook doesn't say."}</p>
      ${!answered && draft ? `<p class="held">The draft it held back: “${esc(draft.answer.replace(/\s*\[\d+\]/g, ""))}” The handbook says: ${esc(a.expected)}</p>` : ""}
      <details class="did"><summary>What it did to get there</summary><ol>${steps.map((s) => `<li>${s}</li>`).join("")}</ol>
      <p class="fine">Written on ${esc(new Date(recorded.recorded.replace(" UTC", "Z").replace(" ", "T")).toLocaleDateString("en-GB", { day: "numeric", month: "long", year: "numeric" }))} by the agent, running ${esc(recorded.model)}, a small open model, in this project's build. This page replays it, so it needs no key.</p></details></div>`;
  openPage(marks[0]?.source ?? found[0]?.c.source ?? FILES[0]);
}
$("answer").addEventListener("click", (e) => {
  const c = e.target.closest("[data-n]");
  if (c) openPage(marks.find((m) => m.n === +c.dataset.n).source, { jump: true });
  const p = e.target.closest("[data-open]");
  if (p) openPage(p.dataset.open, { jump: true });
});

// Any other question: no model runs on this page, so it shows the lines that come closest, in the handbook's own words.
function fromSearch(q, found) {
  const best = found.filter((h) => h.score >= found[0].score * 0.72).map((h) => ({ h, lines: telling(h.c.text, q) })).filter((x) => x.lines.length).slice(0, 3);
  marks = best.map(({ h, lines }) => ({ source: h.c.source, lines }));
  $("answer").innerHTML = best.length
    ? `<div class="reply"><p class="lead">${best.length === 1 ? "The closest lines" : "The closest passages"} in the handbook:</p>
        ${best.map(({ h, lines }) => `<blockquote><p>${lines.map(esc).join(" ")}</p><button type="button" data-open="${esc(h.c.source)}">${esc(titleOf(h.c.source))}</button></blockquote>`).join("")}
        <p class="fine">These are the handbook's own words. Writing a fresh answer takes a language model, which this page doesn't run; the questions below show the answers it writes.</p></div>`
    : `<div class="reply none"><p class="text">The handbook doesn't say.</p><p class="fine">Nothing in it shares a word with this question, so there is nothing to answer from.</p></div>`;
  openPage(marks[0]?.source ?? FILES[0]);
}

/* ---- suggestions ---- */
const asked = (recorded?.answers ?? []).map((a) => a.question);
const pool = asked.length ? asked : data.golden.map((g) => g.question);
function suggest(now) {
  // One from each document first, so the list shows what the handbook covers.
  const seen = new Set(), first = [], rest = [];
  for (const q of pool) {
    if (q === now) continue;
    const src = data.golden.find((g) => g.question === q)?.sources[0] ?? "none";
    (seen.has(src) ? rest : first).push(q);
    seen.add(src);
  }
  $("suggest").innerHTML = [...first, ...rest].slice(0, 7).map((q) => `<button type="button">${esc(q)}</button>`).join("");
}
$("suggest").addEventListener("click", (e) => { const b = e.target.closest("button"); if (b) { run(b.textContent); if (innerWidth < 900) $("search").scrollIntoView({ behavior: "smooth" }); } });
$("ask").addEventListener("submit", (e) => { e.preventDefault(); run($("q").value); $("q").blur(); });

/* ---- the gate, worked out again here and compared with Python's numbers ---- */
function gate() {
  let hits = 0, rr = 0, same = 0;
  const rows = data.golden.map((g) => {
    const mine = search(g.question);
    const rank = mine.findIndex((h) => g.sources.includes(h.c.source)) + 1;
    // Same scores, and the same passages above the last score (passages tied with the
    // last one may be cut in either order).
    const a = mine.filter((h) => h.score > 1e-6).map((h) => [h.c.id, h.score.toFixed(4)]);
    const b = g.hits.filter((h) => h.score > 1e-6).map((h) => [h.id, h.score.toFixed(4)]);
    const scores = (xs) => xs.map(([, s]) => s).join();
    const cut = b.length ? b[b.length - 1][1] : "";
    const above = (xs) => xs.filter(([, s]) => s !== cut).map(([id]) => id).sort().join();
    if (scores(a) === scores(b) && above(a) === above(b)) same++;
    if (g.sources.length && rank) { hits++; rr += 1 / rank; }
    return { g, rank };
  });
  const scored = data.golden.filter((g) => g.sources.length).length;
  const hitRate = hits / scored, mrr = rr / scored, t = data.report.thresholds;
  $("gate-text").innerHTML = `Every push asks ${data.golden.length} questions with known answers. The right page turned up for <b>${hits} of ${scored}</b>, and first in the list for <b>${rows.filter((r) => r.rank === 1).length}</b>. Below ${Math.round(t.hit_rate * 100)}% the build fails. Press one to ask it.`;
  $("golden").innerHTML = rows.map(({ g, rank }) => `<li><button type="button" data-q="${esc(g.question)}"><span>${esc(g.question)}</span><i class="${!g.sources.length ? "na" : rank === 1 ? "first" : rank ? "later" : "miss"}">${!g.sources.length ? "not covered" : rank === 1 ? "found first" : rank ? `found ${["", "", "second", "third", "fourth", "fifth"][rank]}` : "missed"}</i></button></li>`).join("");
  const ok = same === data.golden.length && Math.abs(hitRate - data.report.hit_rate) < 1e-3 && Math.abs(mrr - data.report.mrr) < 1e-3;
  $("parity").textContent = ok
    ? `This page's search gives the same passages and scores as the Python service on all ${data.golden.length} questions (mean reciprocal rank ${mrr.toFixed(2)}).`
    : `This page's search differs from the Python service on ${data.golden.length - same} of ${data.golden.length} questions.`;
  document.body.dataset.parity = ok ? "ok" : "mismatch";
}
$("golden").addEventListener("click", (e) => { const b = e.target.closest("[data-q]"); if (b) { run(b.dataset.q); $("search").scrollIntoView({ behavior: "smooth" }); } });
gate();
// Open on a question the agent answered, so the first thing a visitor sees is an answer and its page.
const good = (recorded?.answers ?? []).filter((a) => a.outcome === "answered");
run(new URLSearchParams(location.search).get("q") ?? (good.find((a) => /leave|hotel/i.test(a.question)) ?? good[0])?.question ?? "What is the hotel limit in London?");
document.body.dataset.ready = "1";
