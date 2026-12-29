// Docwise demo: searches the index CI built, in the browser. Queries are embedded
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

const tokens = (text) => (text.toLowerCase().match(/[a-z0-9]+/g) || []).filter((w) => !STOP.has(w));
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

function highlight(text, q) {
  const words = new Set(tokens(q));
  return esc(text).replace(/[A-Za-z0-9]+/g, (w) => (words.has(w.toLowerCase()) ? `<mark>${w}</mark>` : w));
}

// How close a passage is, in words: relative to the best passage for this question.
function matchLabel(score, top) {
  if (score <= 1e-6) return "No match";
  const r = score / top;
  return r > 0.85 ? "Best match" : r > 0.5 ? "Close match" : "Weak match";
}
// A passage as it reads in the handbook: Markdown headings shown as headings, not as "##" marks.
function passageHtml(text, q) {
  return text.split("\n").filter((l) => l.trim()).map((line) => {
    const m = line.match(/^(#{1,6})\s+(.*)$/);
    return m ? `<p class="ph">${highlight(m[2], q)}</p>` : `<p>${highlight(line, q)}</p>`;
  }).join("");
}

function run(q) {
  $("q").value = q;
  const hits = search(q);
  const top = Math.max(1e-9, hits[0]?.score || 0);
  $("hits").innerHTML = hits.filter((h) => h.score > 1e-6).map((h, i) => `<li class="${h.score > 0 ? "" : "zero"}">
      <div class="hhead"><span class="rank">${i + 1}</span><button type="button" class="src" data-doc="${esc(h.c.source)}">${esc(h.c.source)}</button>
      <span class="sec">${esc(h.c.section.replace(/^\/|\/$/g, "").replace(/\//g, " › "))}</span><span class="score" title="Similarity ${h.score.toFixed(4)}">${matchLabel(h.score, top)}</span></div>
      <div class="bar" aria-hidden="true"><i style="width:${Math.max(0, (100 * h.score) / top).toFixed(1)}%"></i></div>
      ${passageHtml(h.c.text, q)}</li>`).join("");
  const shared = hits.filter((h) => h.score > 0);
  $("verdict").innerHTML = !tokens(q).length
    ? ""
    : shared.length
      ? `<span class="ok">${shared.length} passage${shared.length === 1 ? "" : "s"} share words with the question. The grader decides which of them actually answer it.</span>`
      : `<span class="warn">No passage shares a word with the question, so the grader has nothing to keep and Docwise answers that the docs don't cover it.</span>`;
  if (!hits.some((h) => h.score > 1e-6)) $("hits").innerHTML = '<li class="none">No passage in the handbook shares a word with this question.</li>';
  showRecorded(q);
  $("grade").textContent = fill(data.prompts.grade, { question: q, passages: passages(hits), schema: data.schemas.grade });
  $("answer").textContent = fill(data.prompts.answer, { strict: "", question: q, passages: passages(hits.slice(0, Math.max(1, shared.length))), schema: data.schemas.answer });
}

// A recorded answer, when the question is one of the samples CI ran through the agent.
function showRecorded(q) {
  const box = $("recorded");
  const a = recordedFor.get(q.trim());
  if (!a) {
    box.innerHTML = recorded
      ? `<div class="rec own"><b>Passages found, answer not written here</b><p class="small">Writing a new answer needs a language model, which this page doesn't run. The questions marked with a dot above have answers the agent wrote in CI; the passages below are what it would cite for yours.</p></div>`
      : `<p class="muted small">Writing the answer needs a language model and an API key, so this page stops at the prompts.</p>`;
    return;
  }
  // The agent returns its [n] markers as citations; where the text itself carries none, they go after the answer.
  const text = /\[\d+\]/.test(a.answer) || !a.citations.length ? a.answer : `${a.answer.trim()} ${a.citations.map((c) => `[${c.n}]`).join("")}`;
  const answer = esc(text).replace(/\[(\d+)\]/g, (m, n) => {
    const c = a.citations.find((x) => String(x.n) === n);
    return c ? `<sup class="cite" title="${esc(c.source)}">[${n}]</sup>` : m;
  });
  const sources = [...new Set(a.citations.map((c) => c.source))];
  const held = a.held_back
    ? `<div class="held"><p class="small"><b>Held back by the grounding check.</b> The model's last draft was:</p>
        <blockquote>${esc(a.held_back.draft)}</blockquote>
        <p class="muted small">The check, run by the same small model, marked ${
          a.held_back.check && a.held_back.check.unsupported.length
            ? `"${esc(a.held_back.check.unsupported.join("; "))}"`
            : "the draft"
        } as unsupported, so the agent answered that it couldn't find it rather than risk a wrong answer. The golden set expects: ${esc(a.expected)}</p></div>`
    : "";
  const heading = a.outcome === "answered" ? "Answer" : a.held_back ? "No answer given" : "The docs don't say";
  box.innerHTML = `<div class="rec ${a.outcome === "answered" ? "" : "nf"}">
      <div class="rhead"><b>${heading}</b></div>
      <p>${answer}</p>
      ${sources.length ? `<p class="muted small">Sources: ${sources.map((x) => `<code>${esc(x)}</code>`).join(", ")}</p>` : ""}
      ${held}
      <p class="muted small">${a.searches} search${a.searches === 1 ? "" : "es"}, ${a.drafts} draft${a.drafts === 1 ? "" : "s"}${a.outcome === "answered" ? ", checked against the passages" : ""}.</p>
    </div>
    <p class="muted small">Recorded, not live: on ${esc(String(recorded.recorded).slice(0, 10))} CI ran this question through the same agent with ${esc(recorded.model)}, a small open model on the build machine's processor, so the page needs no API key. In production the service uses a hosted model, which answers in a few seconds.</p>`;
}

// The golden set and the gate, recomputed here and compared with Python's results.
function gate() {
  let hits = 0, rr = 0, same = 0;
  const rows = data.golden.map((g) => {
    const mine = search(g.question);
    const rank = mine.findIndex((h) => g.sources.includes(h.c.source)) + 1;
    const pyRank = g.hits.findIndex((h) => g.sources.includes(byId.get(h.id)?.source)) + 1;
    // Same scores, and the same passages above the last score (passages tied with the
    // last one may be cut in either order).
    const a = mine.filter((h) => h.score > 1e-6).map((h) => [h.c.id, h.score.toFixed(4)]);
    const b = g.hits.filter((h) => h.score > 1e-6).map((h) => [h.id, h.score.toFixed(4)]);
    const scores = (xs) => xs.map(([, s]) => s).join();
    const cut = b.length ? b[b.length - 1][1] : "";
    const above = (xs) => xs.filter(([, s]) => s !== cut).map(([id]) => id).sort().join();
    if (scores(a) === scores(b) && above(a) === above(b)) same++;
    if (g.sources.length) {
      if (rank) { hits++; rr += 1 / rank; }
    }
    return { g, rank, pyRank };
  });
  const scored = data.golden.filter((g) => g.sources.length).length;
  const hitRate = hits / scored, mrr = rr / scored;
  const t = data.report.thresholds;
  $("metrics").innerHTML = [
    [hitRate.toFixed(3), `hit rate (gate ${t.hit_rate})`, hitRate >= t.hit_rate ? "ok" : "bad"],
    [mrr.toFixed(3), `mean reciprocal rank (gate ${t.mrr})`, mrr >= t.mrr ? "ok" : "bad"],
    [String(scored), "golden questions with a known source"],
    [String(data.golden.length - scored), "questions the docs don't answer"],
  ].map(([b, s, c]) => `<div class="stat ${c || ""}"><b>${esc(b)}</b><span>${esc(s)}</span></div>`).join("");
  $("golden").innerHTML = `<tr><th>Question</th><th>Expected source</th><th>Found at</th></tr>` + rows.map(({ g, rank }) =>
    `<tr data-q="${esc(g.question)}"><td>${esc(g.question)}<br><span class="muted small">${esc(g.reference)}</span></td><td class="mono">${esc(g.sources.join(", ") || "none: should be 'not found'")}</td>` +
    `<td>${g.sources.length ? (rank ? `<span class="rk r${Math.min(rank, 3)}">#${rank}</span>` : '<span class="rk miss">missed</span>') : '<span class="muted">n/a</span>'}</td></tr>`).join("");
  const ok = same === data.golden.length && Math.abs(hitRate - data.report.hit_rate) < 1e-3 && Math.abs(mrr - data.report.mrr) < 1e-3;
  $("parity").innerHTML = ok
    ? `Checked on load: this page's search returns the same passages, with the same scores, as the Python retriever on all ${data.golden.length} golden questions, and the same hit rate and MRR as CI's gate (${data.report.passed ? "passed" : "failed"}).`
    : `<span class="err">This page's search differs from the Python retriever on ${data.golden.length - same} of ${data.golden.length} golden questions.</span>`;
  document.body.dataset.parity = ok ? "ok" : "mismatch";
}

function docs() {
  const per = {};
  chunks.forEach((c) => (per[c.source] = (per[c.source] || 0) + 1));
  $("chunking").textContent = `${Object.keys(data.docs).length} Markdown files, split on headings first and then to at most ${data.chunk_size} tokens with ${data.chunk_overlap} of overlap: ${chunks.length} chunks.`;
  $("doclist").innerHTML = Object.keys(data.docs).map((name) => {
    const title = (data.docs[name].match(/^#\s+(.+)$/m) || [, name])[1];
    return `<button type="button" class="doc" data-doc="${esc(name)}"><b>${esc(title)}</b><span class="mono">${esc(name)}</span><span class="muted small">${per[name] || 0} chunks</span></button>`;
  }).join("");
}
function openDoc(name) {
  const view = $("docview");
  view.hidden = false;
  view.innerHTML = `<div class="dvhead"><h3>${esc(name)}</h3><button type="button" id="closedoc">Close</button></div><pre class="doctext">${esc(data.docs[name])}</pre>`;
  $("closedoc").addEventListener("click", () => (view.hidden = true));
  view.scrollIntoView({ behavior: "smooth", block: "start" });
}

$("k").textContent = data.top_k;
const chips = data.golden.slice(0, 9).map((g) => g.question);
for (const a of recorded?.answers ?? []) if (!chips.includes(a.question)) chips.push(a.question);
// Questions with a recorded answer first, so the chips lead with what the agent actually answered.
chips.sort((a, b) => (recordedFor.get(b)?.outcome === "answered") - (recordedFor.get(a)?.outcome === "answered"));
// Four questions in view, the answered ones first; the rest one click away, so the answer stays on the first screen.
const chip = (q) => `<button type="button" class="${recordedFor.get(q)?.outcome === "answered" ? "has-answer" : ""}">${esc(q)}</button>`;
$("suggest").innerHTML = `<span class="try">Try</span>${chips.slice(0, 4).map(chip).join("")}${chips.length > 4 ? `<button type="button" class="more" aria-expanded="false">${chips.length - 4} more questions</button><span class="rest" hidden>${chips.slice(4).map(chip).join("")}</span>` : ""}`;
$("suggest").addEventListener("click", (e) => {
  const b = e.target.closest("button");
  if (!b) return;
  if (b.classList.contains("more")) { const rest = $("suggest").querySelector(".rest"); rest.hidden = !rest.hidden; b.setAttribute("aria-expanded", String(!rest.hidden)); b.textContent = rest.hidden ? `${chips.length - 4} more questions` : "Fewer questions"; return; }
  run(b.textContent);
});
$("ask").addEventListener("submit", (e) => { e.preventDefault(); run($("q").value); });
let timer;
$("q").addEventListener("input", () => { clearTimeout(timer); timer = setTimeout(() => run($("q").value), 200); });
$("golden").addEventListener("click", (e) => { const tr = e.target.closest("tr[data-q]"); if (tr) { run(tr.dataset.q); $("search").scrollIntoView({ behavior: "smooth" }); } });
document.addEventListener("click", (e) => { const b = e.target.closest("[data-doc]"); if (b) openDoc(b.dataset.doc); });
docs();
gate();
// Open on a question the agent answered in CI, so the first thing a visitor sees is a cited answer.
const firstAnswered = (recorded?.answers ?? []).find((a) => a.outcome === "answered" && /hotel|deploy|leave/i.test(a.question))
  ?? (recorded?.answers ?? []).find((a) => a.outcome === "answered");
run(firstAnswered?.question ?? "What is the hotel limit in London?");
document.body.dataset.ready = "1";
