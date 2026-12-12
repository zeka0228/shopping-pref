// Missing-fact diagnosis demo (vanilla JS, no build step)
const $ = (id) => document.getElementById(id);
const esc = (s) => String(s ?? "").replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));
let S = null;          // current session
let sample = null;     // name of the loaded sample, if any
let source = null;     // where the page came from (url / pdf), stored with the session
const MODEL_NAMES = { haiku: "Claude Haiku 5.5", gemini: "Gemini 3.5 Flash-Lite", openai: "GPT", qwen: "Qwen3-4B" };
const ATTR_KO = {
  "water protection": "방수·발수", "pockets": "주머니", "warmth / insulation": "보온·충전재", "warmth": "보온",
  "material": "소재", "colour": "색상", "color": "색상", "fit": "핏", "country of origin": "생산국", "origin": "생산국",
  "weight": "무게", "closure": "여밈(지퍼·단추)", "hood": "후드", "care": "세탁", "size": "사이즈", "length": "길이",
  "price": "가격", "season": "계절", "occasion": "용도", "style": "스타일", "breathability": "통기성",
};
const fp = (p) => (p < 0.001 ? "<.001" : String(p));
// the attribute prompt (copied from the experiments) gives British "colour" as an example, so the model names it that way;
// show American spelling on screen only (stored data and pinned results keep the model's word)
const us = (t) => String(t || "").replace(/\bcolour(s|ed|ing)?\b/gi, (m, e) => (m[0] === "C" ? "Color" : "color") + (e || ""));
const ko = (a) => ATTR_KO[(a || "").toLowerCase()] ? `${ATTR_KO[a.toLowerCase()]} <small>${esc(us(a))}</small>` : esc(us(a));

async function api(path, opts = {}) {
  const r = await fetch(path, { headers: { "Content-Type": "application/json" }, ...opts });
  const t = await r.text();
  let j; try { j = JSON.parse(t); } catch { j = { detail: t }; }
  if (!r.ok) throw new Error(j.detail || r.statusText);
  return j;
}
function busy(btn, on, label) {
  if (on) { btn.dataset.label = btn.textContent; btn.textContent = label || "처리 중…"; btn.disabled = true; }
  else { btn.textContent = btn.dataset.label || btn.textContent; btn.disabled = false; }
}
// progress stages of a running step, read from the server (live path reports where it really is)
async function withStages(step, btn, run) {
  const row = btn.closest(".actions") || btn;  // the list goes under the button row
  let box = row.nextElementSibling?.classList.contains("stages") ? row.nextElementSibling : null;
  if (!box) { box = document.createElement("ol"); box.className = "stages"; row.insertAdjacentElement("afterend", box); }
  box.classList.remove("hidden"); box.innerHTML = "";
  const t0 = Date.now(); let stop = false;
  const draw = (st) => {
    if (!st || st.step !== step) return;
    const sec = ((Date.now() - t0) / 1000).toFixed(0);
    box.innerHTML = st.labels.map((l, i) => {
      const cls = st.done.includes(i) ? "done" : (st.at || []).includes(i) ? "now" : "";
      return `<li class="${cls}">${cls === "done" ? "✓" : cls === "now" ? "●" : "○"} ${esc(l)}${cls === "now" ? ` <span class="sec">${sec}초</span>` : ""}</li>`;
    }).join("");
  };
  const poll = async () => { while (!stop) { try { draw(await api(`/api/sessions/${S.id}/stage`)); } catch {} await new Promise((r) => setTimeout(r, 400)); } };
  poll();
  try { return await run(); } finally { stop = true; box.classList.add("hidden"); }
}
function fail(where, e) {
  const d = document.createElement("div"); d.className = "err"; d.textContent = `오류: ${e.message}`;
  where.appendChild(d); console.error(e);
}
function show(id) { $(id).classList.remove("hidden"); }
function hideFrom(n) { for (let i = n; i <= 5; i++) $("s" + i).classList.add("hidden"); if (n <= 5) $("lane-demo").classList.add("hidden"); }
const pct = (x) => `${Math.round(x * 100)}%`;
function riskHtml(r, before) {
  const miss = r.attributes.filter((x) => x.status !== "stated");
  return `<div class="risk"><div><div class="big">${r.n_missing}<small> / ${r.n_questions}개 질문</small></div>
      <div class="sub" style="margin:0">답이 없음${r.n_partly ? ` · 일부만 ${r.n_partly}` : ""}</div></div>
    <div><div class="what">${before ? `실제 손님 질의 수요의 <b>${pct(r.demand_at_risk)}</b>에서 이 상품을 고를 근거가 페이지에 없습니다 (추정)`
      : `개선 후 고를 근거가 없는 수요: <b>${pct(before === false ? r.demand_at_risk : 0)}</b>`}</div>
      <div class="meter"><div style="width:${r.demand_at_risk * 100}%"></div></div>
      <div class="tags" style="margin:4px 0 0">${miss.slice(0, 12).map((x) => `<span class="tag ${x.status}">${ko(x.attribute)} · ${x.weight}</span>`).join("")}</div>
      <details><summary>이 수치의 근거</summary>${esc(r.basis)} 표시 = 답이 없는 질문의 질의 빈도 합 ÷ 전체(일부만 있으면 절반).</details></div></div>`;
}

// ---------- tooltip
const tip = $("tip");
document.addEventListener("mousemove", (e) => {
  const t = e.target.closest("[data-tip]");
  if (!t) { tip.classList.add("hidden"); return; }
  tip.textContent = t.dataset.tip; tip.classList.remove("hidden");
  tip.style.left = Math.min(e.clientX + 14, innerWidth - 340) + "px"; tip.style.top = e.clientY + 14 + "px";
});

// ---------- bars (horizontal, value labels, signed values grow from a shared zero line)
function barRows(el, rows, series, scale) {
  // rows: [{label, sub, values:{key:num}, tips:{key:str}}], series: [{key, cls, fmt}], scale: {min, max}
  const span = scale.max - scale.min, zero = (-scale.min / span) * 100;
  el.innerHTML = rows.map((r) => `<div class="bar-row"><div class="lab">${r.label}${r.sub ? `<small>${r.sub}</small>` : ""}</div>
    <div class="pair">${series.map((s) => {
      const v = r.values[s.key]; if (v == null) return "";
      const w = Math.abs(v) / span * 100, left = v < 0 ? zero - w : zero;
      return `<div class="bar" data-tip="${esc(r.tips?.[s.key] || "")}"><div style="width:${left}%"></div>
        <div class="b" style="width:${w}%;background:var(${s.cls})"></div><span class="v">${s.fmt(v)}</span></div>`;
    }).join("")}</div></div>`).join("");
}

// ---------- status + evidence
async function init() {
  try {
    const st = await api("/api/status");
    const idx = st.index === "rag" ? "실제 질의 색인(RAG)" : st.index === "fallback" ? "대체 색인(공개 질의 100개)" : "색인 불러오는 중";
    $("status").innerHTML = `${st.mock ? "<b>모의 모드</b> · " : ""}${idx}<br>비교 모델: ${st.models.map((m) => MODEL_NAMES[m] || m).join(", ")}`;
  } catch (e) { $("status").textContent = "서버 연결 안 됨"; }
  try {
    const ev = await api("/api/evidence");
    barRows($("evidence-chart"), ev.drop.map((d) => ({
      label: esc(d.model), sub: `${d.pairs}쌍, 차이 p ${fp(d.p)}`,
      values: { drop: d.drop_answer_pp, unrel: d.drop_unrelated_pp },
      tips: { drop: `답 문장 빼기 ${d.drop_answer_pp}%p`, unrel: `무관 문장 빼기 ${d.drop_unrelated_pp}%p` },
    })), [{ key: "drop", cls: "--series-drop", fmt: (v) => `${v > 0 ? "+" : ""}${v}%p` },
          { key: "unrel", cls: "--series-unrel", fmt: (v) => `${v > 0 ? "+" : ""}${v}%p` }], { min: -70, max: 10 });
    const add = ev.add.map((a) => `${esc(a.model)} +${a.facts_only_pp}%p (p ${fp(a.p)})`).join(", ");
    $("evidence-src").textContent = `반대로 빠진 사실을 평서문으로 더하면: ${add} (맞는 질의 40개). Qwen3-4B는 더할 때 반대 방향이라 변경 전후를 여러 모델로 확인합니다. 출처: ${ev.source}`;
  } catch (e) { fail($("evidence"), e); }
  try {
    const ss = await api("/api/sessions");
    $("saved").innerHTML = `<option value="">저장된 시연 다시 보기…</option>` + ss.map((s) =>
      `<option value="${s.id}">${esc(s.created.slice(5, 16))} · ${esc(s.name)} · ${s.steps.filter(Boolean).length}단계</option>`).join("");
  } catch (e) { /* no sessions yet */ }
}

// ---------- step 1
$("load-sample").onclick = async () => {
  const s = await api("/api/samples/T");
  $("name").value = s.name; $("page").value = s.page_text; sample = "T"; source = null; $("facts").value = "";
  $("sample-note").textContent = "예시 상품은 실험용 가짜 상품 T입니다. 판매자 자동 응답은 T의 사실표에 있는 내용만 씁니다.";
};
$("page").addEventListener("input", () => { sample = null; $("sample-note").textContent = ""; });

// ---------- import from a link or a PDF
function fillFromExtract(r) {
  $("name").value = r.name; $("page").value = r.page_text; sample = null;
  $("facts").value = Object.keys(r.fact_sheet).length ? JSON.stringify(r.fact_sheet, null, 1) : "";
  if (Object.keys(r.fact_sheet).length) $("fs-box").open = true;
  source = r.source;
  const img = r.source.images?.count;
  const bits = [`${r.source.kind === "url" ? "링크" : "PDF"}에서 설명 문장 ${r.page_text ? r.page_text.split(/(?<=[.!?])\s+/).length : 0}개, 사실 ${Object.keys(r.fact_sheet).length}개를 가져왔습니다.`];
  if (r.dropped_sentences.length) bits.push(`원문에서 찾을 수 없는 문장 ${r.dropped_sentences.length}개는 뺐습니다.`);
  if (!r.verbatim_checked) bits.push("글자층이 없는 PDF라 원문 대조는 못 했습니다. 내용을 확인해 주세요.");
  if (r.not_a_product_page) bits.push("상품 하나의 페이지가 아닌 것 같습니다.");
  if (r.source.truncated) bits.push("페이지가 길어 앞부분만 읽었습니다.");
  $("import-note").innerHTML = esc(bits.join(" ")) + (img ? ` <span class="note-img">이미지 ${img}개는 읽지 않았습니다(이미지 속 사실은 추후 구축).</span>` : "");
  $("sample-note").textContent = "";
}
// after a PDF upload the address box shows the file and is locked; the link button becomes "초기화" (user 04:14)
function lockForPdf(name) {
  $("url").value = `PDF: ${name}`; $("url").readOnly = true; $("url").classList.add("locked");
  $("fetch").textContent = "초기화"; $("fetch").dataset.mode = "reset";
}
function unlockUrl() {
  $("url").value = ""; $("url").readOnly = false; $("url").classList.remove("locked");
  $("fetch").textContent = "링크 읽기"; $("fetch").dataset.mode = "";
}
$("fetch").onclick = async () => {
  if ($("fetch").dataset.mode === "reset") { unlockUrl(); return; }
  const btn = $("fetch"); busy(btn, true, "읽는 중…");
  try { fillFromExtract(await api("/api/extract", { method: "POST", body: JSON.stringify({ url: $("url").value.trim() }) })); }
  catch (e) { $("import-note").innerHTML = `<span class="err">${esc(e.message)}</span>`; }
  busy(btn, false);
};
$("pdf").onchange = async (e) => {
  const f = e.target.files[0]; if (!f) return;
  $("import-note").textContent = `${f.name} 읽는 중…`;
  try {
    const b64 = await new Promise((ok, no) => { const r = new FileReader(); r.onload = () => ok(r.result.split(",")[1]); r.onerror = no; r.readAsDataURL(f); });
    fillFromExtract(await api("/api/extract", { method: "POST", body: JSON.stringify({ pdf_b64: b64, pdf_name: f.name }) }));
    lockForPdf(f.name);
  } catch (err) { $("import-note").innerHTML = `<span class="err">${esc(err.message)}</span>`; }
  e.target.value = "";
};
function readFacts() {
  const t = $("facts").value.trim(); if (!t) return {};
  try { return JSON.parse(t); } catch { throw new Error("사실표가 올바른 JSON이 아닙니다"); }
}

$("start").onclick = async () => {
  const btn = $("start"); hideFrom(2); busy(btn, true, "실제 질의 찾는 중…");
  try {
    S = await api("/api/sessions", { method: "POST", body: JSON.stringify({ name: $("name").value || "상품", page_text: $("page").value, sample, fact_sheet: readFacts(), source }) });
    const q = await withStages("questions", btn, () => api(`/api/sessions/${S.id}/questions`, { method: "POST" }));
    S.steps = { questions: q }; renderQuestions(q);
    btn.textContent = "빠진 사실 진단 중…";
    const d = await withStages("diagnose", btn, () => api(`/api/sessions/${S.id}/diagnose`, { method: "POST" }));
    S.steps.diagnose = d; renderDiagnose(d);
  } catch (e) { fail($("s1"), e); }
  busy(btn, false);
};

$("saved").onchange = async (e) => {
  if (!e.target.value) return;
  hideFrom(2);
  S = await api(`/api/sessions/${e.target.value}`);
  sample = S.sample; $("name").value = S.name; $("page").value = S.page_text;
  $("facts").value = Object.keys(S.fact_sheet || {}).length ? JSON.stringify(S.fact_sheet, null, 1) : "";
  const st = S.steps;
  if (st.questions) renderQuestions(st.questions);
  if (st.diagnose) renderDiagnose(st.diagnose, st.answers?.answers);
  if (st.generate) renderGenerate(st.generate);
  if (st.measure) renderMeasure(st.measure);
};

// ---------- step 2
function renderQuestions(q) {
  show("s2");
  const src = Object.entries(q.sources).map(([k, v]) => `${k.toUpperCase()} ${v}`).join(", ");
  $("q-meta").textContent = `실제 손님 질의 ${q.k}개를 찾았습니다 (${src}${q.index === "fallback" ? ", 대체 색인" : ""}). 막대 = 그 속성을 묻는 질의 수. 실측 감점이 아니라 수요 빈도입니다.`;
  const max = Math.max(1, ...q.questions.map((x) => x.weight));
  const byId = Object.fromEntries(q.retrieved.map((r) => [r.id, r]));
  $("qlist").innerHTML = q.questions.map((x, i) => `<div class="q" data-i="${i}" data-tip="눌러서 예시 질의 보기">
      <div>${ko(x.attribute)}</div><div class="track"><div class="fill" style="width:${x.weight / max * 100}%"></div></div>
      <div class="w">${x.weight}개</div></div>
      <div class="q-ex hidden" id="qex${i}">${x.example_query_ids.slice(0, 4).map((id) =>
        `“${esc((byId[id]?.text || id).slice(0, 160))}” <small>${esc(id.split(":")[0])}</small>`).join("<br>")}</div>`).join("");
  document.querySelectorAll(".q").forEach((el) => el.onclick = () => $("qex" + el.dataset.i).classList.toggle("hidden"));
}

// ---------- step 3
function renderDiagnose(d, prev) {
  show("s3");
  $("risk-before").innerHTML = d.risk ? `<h3>놓칠 위험 (개선 전)</h3>` + riskHtml(d.risk, true) : "";
  const label = { stated: "있음", partly: "일부", missing: "없음" };
  $("diag").innerHTML = `<h3>페이지 진단: 손님이 묻는 속성이 글에 있나</h3><div class="tags">${d.diagnosis.map((x) =>
    `<span class="tag ${x.in_page_text}" data-tip="${esc(x.fact_sheet_value)}">${label[x.in_page_text]} · ${ko(x.attribute)}</span>`).join("")}</div>`;
  const pv = Object.fromEntries((prev || []).map((a) => [a.attribute, a]));
  // one input per question kind: a value to write (brand, origin…) → text box only; a closed set → its options + 모름;
  // otherwise 예 / 아니오 / 모름. An empty value box counts as "don't know".
  const kind = (c) => (c.options && c.options.length ? "opt" : c.needs_value ? "val" : "yn");
  $("checklist").innerHTML = `<h3>판매자 확인 질문 ${d.seller_checklist.length}개</h3>` + d.seller_checklist.map((c, i) => `
    <div class="ck" data-kind="${kind(c)}" data-attr="${esc(c.attribute)}" data-q="${esc(c.question)}" data-opts="${esc(JSON.stringify((c.options || []).map((o) => o.value)))}">
      <div class="rank">${i + 1}</div>
      <div><div class="qk">${esc(c.question_ko)}</div><div class="qe">${esc(us(c.question))}</div>
        <div class="wt">${ko(c.attribute)}${c.weight ? ` · 묻는 질의 ${c.weight}개` : ""}</div></div>
      ${kind(c) === "val" ? "<div></div>" : `<div class="seg">${(kind(c) === "opt"
        ? [...c.options.map((o, k) => ({ v: `opt:${k}`, t: o.label_ko || o.value, on: pv[c.attribute]?.answer === "yes" && (pv[c.attribute]?.value || "") === o.value })),
           { v: "unknown", t: "모름", on: pv[c.attribute]?.answer === "unknown" }]
        : ["yes", "no", "unknown"].map((v) => ({ v, t: { yes: "예", no: "아니오", unknown: "모름" }[v], on: pv[c.attribute]?.answer === v })))
        .map((o) => `<label><input type="radio" name="a${i}" value="${o.v}" ${o.on ? "checked" : ""}>${esc(o.t)}</label>`).join("")}</div>`}
      ${kind(c) === "val" ? `<input class="val" placeholder="값을 적어 주세요 (꼭 필요한 정보예요)" value="${esc(pv[c.attribute]?.answer === "yes" ? pv[c.attribute]?.value || "" : "")}">` : ""}
      <div class="warn-unk hidden">${kind(c) === "val" ? "비워 두면 모름으로 처리돼요. " : ""}이 질문은 보충될 때까지 AI 추천에서 완전히 노출되지 않을 수 있어요. 이 속성을 묻는 손님에게는 고를 근거가 없기 때문이에요(실측: 답 문장이 없으면 선택률이 평균 3~13%로 떨어짐).</div>
    </div>`).join("");
  $("auto").classList.toggle("hidden", !sample);
  document.querySelectorAll(".ck").forEach((el) => {
    syncWarn(el);
    el.querySelectorAll("input[type=radio]").forEach((r) => r.addEventListener("change", () => syncWarn(el)));
    const v = el.querySelector(".val"); if (v) { if (v.value) el.dataset.touched = "1"; v.addEventListener("change", () => { el.dataset.touched = "1"; syncWarn(el); }); }
  });
}

// warning: "모름" picked, or a value box left empty after the seller has been through it
function syncWarn(el) {
  const v = el.querySelector(".val");
  const unk = v ? el.dataset.touched && !v.value.trim() : el.querySelector("input[type=radio]:checked")?.value === "unknown";
  el.querySelector(".warn-unk").classList.toggle("hidden", !unk);
}

function readAnswers() {
  return [...document.querySelectorAll(".ck")].map((el) => {
    const base = { attribute: el.dataset.attr, question: el.dataset.q };
    const box = el.querySelector(".val");
    if (box) { const t = box.value.trim(); return { ...base, answer: t ? "yes" : "unknown", value: t }; }
    const v = el.querySelector("input[type=radio]:checked")?.value || "unknown";
    if (v.startsWith("opt:")) return { ...base, answer: "yes", value: JSON.parse(el.dataset.opts || "[]")[+v.slice(4)] };  // the chosen option is the fact
    return { ...base, answer: v, value: "" };
  });
}

$("auto").onclick = async () => {
  const btn = $("auto"); busy(btn, true, "판매자 사실표에서 답하는 중…");
  try {
    const r = await api(`/api/sessions/${S.id}/auto_answer`, { method: "POST" });
    const m = Object.fromEntries(r.answers.map((a) => [a.attribute, a]));
    document.querySelectorAll(".ck").forEach((el) => {
      const a = m[el.dataset.attr]; if (!a) return;
      const opts = JSON.parse(el.dataset.opts || "[]"), box = el.querySelector(".val");
      if (box) { box.value = a.answer === "yes" ? a.value || "" : ""; el.dataset.touched = "1"; }
      else if (opts.length) {  // choice question: pick the option the answer names, if any
        const k = a.answer === "unknown" ? -1 : opts.findIndex((o) => (a.value || "").toLowerCase().includes(o.toLowerCase()));
        el.querySelector(k < 0 ? 'input[value="unknown"]' : `input[value="opt:${k}"]`).checked = true;
      } else el.querySelector(`input[value=${a.answer}]`).checked = true;
      syncWarn(el);
    });
  } catch (e) { fail($("s3"), e); }
  busy(btn, false);
};

$("gen").onclick = async () => {
  const btn = $("gen"); hideFrom(4); busy(btn, true, "사실 문장 만들고 검사하는 중…");
  try {
    const ans = readAnswers();
    document.querySelectorAll(".ck").forEach((el) => { el.dataset.touched = "1"; syncWarn(el); });  // empty value boxes = 모름: warn
    const g = await withStages("generate", btn, () => api(`/api/sessions/${S.id}/generate`, { method: "POST", body: JSON.stringify({ answers: ans }) }));
    S.steps.answers = { answers: ans };
    S.steps.generate = g; renderGenerate(g);
  } catch (e) { fail($("s3"), e); }
  busy(btn, false);
};

// ---------- step 4
function renderGenerate(g) {
  show("s4");
  const rb = S.steps.diagnose?.risk, ra_ = g.risk_after;
  const unk = (S.steps.answers?.answers || []).filter((x) => x.answer !== "yes" && x.answer !== "no");
  const unkHtml = unk.length ? `<div class="warn-box"><b>보충이 필요한 질문 ${unk.length}개</b> · 아래 속성은 판매자가 답할 때까지 AI 추천에서 완전히 노출되지 않을 수 있어요.<div class="tags" style="margin:6px 0 0">${unk.map((x) => `<span class="tag missing">${ko(x.attribute)}</span>`).join("")}</div></div>` : "";
  $("risk-after").innerHTML = unkHtml + (ra_ ? `<h3>놓칠 위험: 개선 전 ${rb ? pct(rb.demand_at_risk) : "–"} → 개선 후 ${pct(ra_.demand_at_risk)}</h3>` + riskHtml(ra_, true) : "");
  $("added").innerHTML = g.added_sentences.length ? g.added_sentences.map((a) => `<div class="add">
      <div>${esc(a.sentence)}<div class="src">근거: ${esc(a.source_field)} · ${a.n_words}단어</div>
      ${a.unsupported_claims?.length ? `<div class="err">사실표에 없는 주장: ${esc(a.unsupported_claims.join(", "))}</div>` : ""}</div>
      <span class="badge ${a.fact_check}">${a.fact_check === "pass" ? "사실 검사 통과" : "제외됨"}</span></div>`).join("")
    : `<p class="sub">추가할 사실이 없습니다. 판매자가 '예/아니오'로 답한 항목이 없거나 이미 페이지에 있습니다.</p>`;
  const c = g.checks;
  $("checks").innerHTML = [
    `기존 문장 보존 ${c.originals_kept}`, `사실 검사 실패 ${c.fact_check_failed}개`,
    `질의 문장 베끼기 ${c.copied_query_text.length}건`, `${c.words_before} → ${c.words_after}단어`,
    c.over_length_cap ? `길이 상한(+${c.length_cap_words}) 초과` : `길이 상한 +${c.length_cap_words} 안`,
  ].map((t) => `<span>${esc(t)}</span>`).join("");
  $("before").textContent = g.page_before;
  let html = esc(g.page_after);
  g.added_sentences.filter((a) => a.fact_check === "pass").forEach((a) => {
    html = html.replace(esc(a.sentence.trim()), `<mark>${esc(a.sentence.trim())}</mark>`);
  });
  $("after").innerHTML = html;
  show("s5"); $("lane-demo").classList.remove("hidden");
  ["verdict", "measure-chart", "misfit-chart", "tiles", "m-table", "shelf-rank"].forEach((i) => $(i).innerHTML = "");
  $("m-legend").classList.add("hidden"); $("m-progress").textContent = "";
  const isT = (S.sample || sample) === "T";
  $("misfit-col").classList.toggle("hidden", !isT);
  $("fit-h").textContent = isT ? "이 상품에 맞는 질의: 최종 채택률" : "이 상품을 찾는 실제 질의(질문 목록에 안 쓴 것): 최종 채택률";
}

// ---------- step 5
$("measure").onclick = async () => {
  const btn = $("measure"); busy(btn, true, "모델들에게 묻는 중…");
  try {
    await api(`/api/sessions/${S.id}/measure`, { method: "POST" });
    for (;;) {
      await new Promise((r) => setTimeout(r, 1200));
      const s = await api(`/api/sessions/${S.id}`);
      const p = s.progress || {};
      if (p.total) $("m-progress").textContent = Object.entries(p.done).map(([m, n]) => `${MODEL_NAMES[m] || m} ${n}/${p.total}`).join(" · ");
      if (p.state === "error") throw new Error(p.error);
      if (s.steps.measure) { S = s; renderMeasure(s.steps.measure); break; }
    }
  } catch (e) { fail($("s5"), e); }
  busy(btn, false);
};

function renderMeasure(m) {
  show("s5"); $("lane-demo").classList.remove("hidden");
  const name = (k) => MODEL_NAMES[k] || k;
  const sgn = (x) => `${x > 0 ? "+" : ""}${x}%p`;
  $("tiles").innerHTML = Object.entries(m.models).map(([k, r]) => r.fit.lift_pp == null ? "" : `<div class="tile">
      <div class="m">${esc(name(k))} · 최종 채택률</div>
      <div class="n">${pct(r.fit.before)}<span>→</span>${pct(r.fit.after)}</div>
      <div class="d">${sgn(r.fit.lift_pp)} · p ${fp(r.fit.p)} · 오른 질의 ${r.fit.up} / 내린 질의 ${r.fit.down}</div></div>`).join("");
  const v = { keep: ["변경 유지", "측정한 모델에서 크게 떨어진 곳이 없습니다."],
    warning: ["경고: 한 모델에서 떨어짐", `${m.falling_models.map(name).join(", ")}에서 5%p 넘게 내려갔습니다. 막지는 않고 알려 드립니다(R16).`],
    revert: ["되돌림 권고", "여러 모델에서 함께 떨어졌습니다(R16)."] }[m.verdict];
  $("verdict").innerHTML = `<div class="verdict ${m.verdict}">${v[0]}<span>${v[1]} 시뮬레이션은 영어 재킷 진열대 하나에서의 선택이며 실제 매출이 아닙니다. 측정하지 않은 모델은 약속하지 않습니다.</span></div>`;
  const rows = (part) => Object.entries(m.models).filter(([, r]) => r[part] && r[part].before != null).map(([k, r]) => ({
    label: esc(name(k)), sub: `${sgn(r[part].lift_pp)} · p ${fp(r[part].p)}`,
    values: { before: r[part].before * 100, after: r[part].after * 100 },
    tips: { before: `개선 전 ${(r[part].before * 100).toFixed(1)}%`, after: `개선 후 ${(r[part].after * 100).toFixed(1)}%` } }));
  const ser = [{ key: "before", cls: "--series-before", fmt: (x) => `${x.toFixed(1)}%` }, { key: "after", cls: "--series-after", fmt: (x) => `${x.toFixed(1)}%` }];
  barRows($("measure-chart"), rows("fit"), ser, { min: 0, max: 100 });
  const hasMis = m.queries.misfit && Object.values(m.models).some((r) => r.misfit);
  $("misfit-col").classList.toggle("hidden", !hasMis);
  if (hasMis) barRows($("misfit-chart"), rows("misfit"), ser, { min: 0, max: 100 });
  $("m-legend").classList.remove("hidden");
  const nq = m.queries.fit.length + (m.queries.misfit?.length || 0);
  $("m-progress").innerHTML = (m.precomputed ? `<b>사전 측정값</b> · ${esc((m.measured_at || "").slice(0, 16).replace("T", " "))} · ` : "") +
    `${esc(Object.values(m.model_ids || {}).join(", "))} · 질의 ${nq}개 × 자리 ${m.rotations.length}회전 × 전/후 = 모델당 ${m.n_calls_per_model}회 호출` +
    (m.precomputed && m.same_page_after === false ? " · 지금 만든 문장과 조금 다른 사전 측정 페이지 기준" : "") +
    (m.shelf_kind && !m.shelf_kind.startsWith("experiment") ? " · 시연용으로 구성한 진열대(가상 경쟁 상품 7개)" : "");
  const sb = m.share_by_product || {};
  $("shelf-rank").innerHTML = Object.entries(sb).map(([k, v]) => `<div class="rank-col"><h3>${esc(name(k))}: 누가 뽑혔나 (맞는 질의)</h3>
    <div class="twocol">${["before", "after"].map((c) => `<div><div class="sub" style="margin:0 0 4px">${c === "before" ? "개선 전" : "개선 후"}</div>
      ${(v[c] || []).slice(0, 4).map((x, i) => `<div class="rk ${x.id === "T" ? "me" : ""}"><span>${i + 1}</span>${esc(x.name)}<b>${pct(x.share)}</b></div>`).join("")}</div>`).join("")}</div></div>`).join("");
  const models = Object.keys(m.models);
  const table = (part, title) => `<tr><th colspan="${models.length + 1}">${title}</th></tr>` + m.queries[part].map((q) => `<tr><td>${esc(q.text)}</td>${models.map((k) => {
    const x = m.models[k][part]?.per_query?.[q.id]; return `<td class="n">${x ? `${Math.round(x[0] * 100)} → ${Math.round(x[1] * 100)}` : "–"}</td>`; }).join("")}</tr>`).join("");
  $("m-table").innerHTML = `<summary>질의별 표 보기 (채택률 %, 전 → 후)</summary><table><tr><th>질의</th>${models.map((k) => `<th>${esc(name(k))}</th>`).join("")}</tr>
    ${table("fit", "맞는 질의")}${hasMis ? table("misfit", "안 맞는 질의") : ""}</table>`;
}

init();
