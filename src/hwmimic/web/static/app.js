"use strict";
const $ = (s, el = document) => el.querySelector(s);
const $$ = (s, el = document) => [...el.querySelectorAll(s)];
const state = { write: null, env: null };

// ---------- helpers ----------
async function api(path, opts = {}) {
  const res = await fetch(path, opts);
  if (!res.ok) {
    let msg = `${res.status} ${res.statusText}`;
    try { const j = await res.json(); msg = typeof j.detail === "string" ? j.detail : JSON.stringify(j.detail); } catch {}
    throw new Error(msg);
  }
  return res;
}
const postJSON = (path, body) => api(path, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) });

async function poll(jobId, onTick) {
  for (;;) {
    const job = await (await api(`/api/jobs/${jobId}`)).json();
    onTick(job);
    if (job.status === "done") return job;
    if (job.status === "failed") throw new Error(job.error || "The job failed.");
    await new Promise(r => setTimeout(r, 1200));
  }
}

function saveBlob(blob, name) {
  const a = Object.assign(document.createElement("a"), { href: URL.createObjectURL(blob), download: name });
  document.body.append(a); a.click(); a.remove(); setTimeout(() => URL.revokeObjectURL(a.href), 2000);
}

function settingsFrom(form, extra = {}) {
  const v = n => form.elements[n];
  const num = (n, d) => (v(n) && v(n).value !== "" ? Number(v(n).value) : d);
  return {
    box_w: num("box_w", 120), box_h: num("box_h", 40), size_pt: num("size_pt", 14), spacing: num("spacing", 1.6),
    pen: num("pen", 0.5), colour: v("colour") ? v("colour").value : "#1f3a8a",
    align: v("align") ? v("align").value : "left", natural: v("natural") ? v("natural").checked : true,
    seed: num("seed", 0), ...extra,
  };
}

function bindOutputs(form) {
  $$("output[data-for]", form).forEach(o => {
    const input = form.elements[o.dataset.for];
    const show = () => { o.value = o.dataset.for === "size_pt" ? `${input.value} pt` : Number(input.value).toFixed(2).replace(/0$/, ""); };
    input.addEventListener("input", show); show();
  });
}

const profile = () => $("#profile").value;

// ---------- tabs ----------
$$(".tab").forEach(t => t.addEventListener("click", () => {
  $$(".tab").forEach(x => x.setAttribute("aria-selected", String(x === t)));
  $$(".pane").forEach(p => { p.hidden = p.id !== `pane-${t.dataset.tab}`; });
}));

// ---------- candidates ----------
async function loadProfiles() {
  const list = await (await api("/api/profiles")).json();
  const sel = $("#profile"), keep = sel.value;
  sel.innerHTML = list.length ? "" : `<option value="">No candidates yet</option>`;
  for (const p of list) {
    const o = new Option(`${p.name}${p.consent ? "" : " (no consent)"}`, p.slug);
    o.disabled = !p.consent; sel.append(o);
  }
  if ([...sel.options].some(o => o.value === keep && !o.disabled)) sel.value = keep;
  const ul = $("#people-list");
  ul.innerHTML = list.length ? "" : `<li class="meta">Nobody yet. Print a form, then add the candidate here.</li>`;
  for (const p of list) {
    const li = document.createElement("li");
    li.innerHTML = `<strong></strong>
      ${p.sample_line ? `<img alt="A line of their handwriting" src="/api/profiles/${p.slug}/lines/${p.sample_line}.png">` : ""}
      <span class="meta"></span>`;
    $("strong", li).textContent = p.name;
    $(".meta", li).textContent = `${p.lines} sample lines, ${p.consent ? "consent on file" : "no consent recorded"}` +
      (p.scored ? `, ${p.usable} usable as style references` : ", not tested yet");
    if (p.consent) {
      const b = Object.assign(document.createElement("button"), { className: "ghost", type: "button", textContent: p.scored ? "Re-test sample lines" : "Test sample lines" });
      b.addEventListener("click", async () => {
        b.disabled = true;
        try {
          const job = await (await api(`/api/profiles/${p.slug}/score`, { method: "POST" })).json();
          await poll(job.id, j => { b.textContent = j.message || "Testing…"; });
          await loadProfiles();
        } catch (e) { b.textContent = e.message; b.disabled = false; }
      });
      li.append(b);
    }
    ul.append(li);
  }
}

$("#form-download").addEventListener("submit", async e => {
  e.preventDefault();
  const res = await api("/api/form", { method: "POST", body: new FormData(e.target) });
  saveBlob(await res.blob(), `sample-form-${e.target.elements.name.value || "candidate"}.pdf`);
});

const up = $("#form-upload");
up.elements.consent_date.valueAsDate = new Date();
$$('input[name="source"]', up).forEach(r => r.addEventListener("change", () => {
  const letter = up.elements.source.value === "letter";
  $$(".src-letter", up).forEach(el => { el.hidden = !letter; });
  $$(".src-form", up).forEach(el => { el.hidden = letter; });
}));
up.addEventListener("submit", async e => {
  e.preventDefault();
  const msg = $("#upload-msg"), btn = $("button[type=submit]", up);
  const letter = up.elements.source.value === "letter";
  const fd = new FormData(up);
  fd.set("force", up.elements.force.checked ? "true" : "false");
  if (letter && !up.elements.pdf.files.length) { msg.textContent = "Choose the scanned letter PDF."; return; }
  if (!letter && !up.elements.image.files.length) { msg.textContent = "Choose the photo or scan of the form."; return; }
  btn.disabled = true; msg.className = "msg"; msg.textContent = "Reading the handwriting…";
  try {
    const r = await (await api(letter ? "/api/profiles/from-letter" : "/api/profiles/from-form", { method: "POST", body: fd })).json();
    msg.textContent = `Added ${r.slug} with ${r.lines} sample lines. Test their sample lines next.`;
    await loadProfiles();
  } catch (err) { msg.className = "msg warn"; msg.textContent = err.message; }
  finally { btn.disabled = false; }
});

// ---------- shared writing flow ----------
function renderResult(box, data, kind) {
  const flagged = data.flagged;
  box.innerHTML = `
    <ul class="flags">${data.lines.map(l => `<li class="${l.flagged ? "bad" : ""}"></li>`).join("")}</ul>
    ${data.overflow ? `<p class="warn">The writing spills outside the box. Make the size smaller or the box bigger.</p>` : ""}
    <div class="downloads">
      <button type="button" class="ghost" data-fmt="svg">Download SVG</button>
      <button type="button" class="ghost" data-fmt="pdf">Download PDF</button>
      <button type="button" class="ghost" data-fmt="png">Download PNG</button>
      ${flagged ? `<label class="check"><input type="checkbox" class="anyway"> Export anyway</label>` : ""}
    </div><p class="msg" role="status"></p>`;
  $$(".flags li", box).forEach((li, i) => {
    const l = data.lines[i];
    li.textContent = l.flagged ? `“${l.text}” (read as “${l.recognized}”)` : `“${l.text}”`;
  });
  $$("button[data-fmt]", box).forEach(b => b.addEventListener("click", async () => {
    const st = state[kind];
    const anyway = $(".anyway", box);
    try {
      const res = await postJSON(`/api/jobs/${st.job}/export`, { fmt: b.dataset.fmt, settings: st.settings(), allow_flagged: !!(anyway && anyway.checked) });
      saveBlob(await res.blob(), `${kind === "env" ? "envelope" : "handwriting"}.${b.dataset.fmt}`);
    } catch (e) { $(".msg", box).textContent = e.message; $(".msg", box).className = "msg warn"; }
  }));
}

function showSvg(kind, data) {
  if (kind === "write") {
    const sheet = $("#sheet-write");
    sheet.style.aspectRatio = `${data.box.w} / ${data.box.h}`;
    sheet.innerHTML = data.svg;
  } else {
    const env = $("#sheet-env"), p = data.page;
    env.style.aspectRatio = `${p.w} / ${p.h}`;
    env.innerHTML = `<span class="stamp" aria-hidden="true"></span><div class="addr"></div>`;
    Object.assign($(".addr", env).style, {
      left: `${(p.x / p.w) * 100}%`, top: `${(p.y / p.h) * 100}%`,
      width: `${(data.box.w / p.w) * 100}%`, height: `${(data.box.h / p.h) * 100}%`,
    });
    $(".addr", env).innerHTML = data.svg;
  }
}

async function runWrite(kind, form, start) {
  const resultBox = kind === "write" ? $("#result-write") : $("#result-env");
  const btns = $$("button", form);
  if (!profile()) { resultBox.innerHTML = `<p class="warn">Add a candidate with consent first (Candidates tab).</p>`; return; }
  btns.forEach(b => { b.disabled = true; });
  resultBox.innerHTML = `<p class="status" role="status">Starting…</p><div class="bar"><i></i></div>`;
  try {
    const job = await (await start()).json();
    await poll(job.id, j => { $(".status", resultBox).textContent = j.message || "Working…"; });
    state[kind] = { job: job.id, settings: () => settingsFrom(form) };
    const data = await (await postJSON(`/api/jobs/${job.id}/render`, settingsFrom(form))).json();
    showSvg(kind, data);
    renderResult(resultBox, data, kind);
  } catch (e) {
    resultBox.innerHTML = `<p class="warn"></p>`; $(".warn", resultBox).textContent = e.message;
  } finally { btns.forEach(b => { b.disabled = false; }); }
}

function liveRerender(kind, form) {
  let t;
  $$(".live input, .live select, input[name=size_pt], input[name=spacing]", form).forEach(el => el.addEventListener("input", () => {
    if (!state[kind]) return;
    clearTimeout(t);
    t = setTimeout(async () => {
      try { showSvg(kind, await (await postJSON(`/api/jobs/${state[kind].job}/render`, settingsFrom(form))).json()); } catch {}
    }, 120);
  }));
}

// ---------- write ----------
const wf = $("#write-form");
bindOutputs(wf); liveRerender("write", wf);
const startWrite = () => postJSON("/api/write", { profile: profile(), text: wf.elements.text.value, settings: settingsFrom(wf) });
wf.addEventListener("submit", e => { e.preventDefault(); runWrite("write", wf, startWrite); });
$("#write-again").addEventListener("click", () => { wf.elements.seed.value = Number(wf.elements.seed.value) + 1; runWrite("write", wf, startWrite); });

// ---------- envelope ----------
const ef = $("#env-form");
bindOutputs(ef); liveRerender("env", ef);
const startEnv = () => postJSON("/api/envelope", {
  profile: profile(), name_lines: [ef.elements.name.value], street_lines: [ef.elements.a1.value, ef.elements.a2.value],
  town: ef.elements.town.value, postcode: ef.elements.postcode.value, envelope: ef.elements.envelope.value,
  settings: settingsFrom(ef),
});
ef.addEventListener("submit", e => { e.preventDefault(); runWrite("env", ef, startEnv); });
$("#env-again").addEventListener("click", () => { ef.elements.seed.value = Number(ef.elements.seed.value) + 1; runWrite("env", ef, startEnv); });
ef.elements.envelope.addEventListener("change", () => { $("#sheet-env").style.aspectRatio = { DL: "220/110", C5: "229/162", C6: "162/114" }[ef.elements.envelope.value]; });

// ---------- merge ----------
const mf = $("#merge-form");
const syncMode = () => $$(".note-only", mf).forEach(el => { el.hidden = mf.elements.mode.value !== "letter"; });
mf.elements.mode.addEventListener("change", syncMode); syncMode();
mf.addEventListener("submit", async e => {
  e.preventDefault();
  const out = $("#merge-status"), btn = $("button[type=submit]", mf);
  if (!profile()) { out.innerHTML = `<p class="warn">Add a candidate with consent first.</p>`; return; }
  const fd = new FormData();
  fd.set("profile", profile()); fd.set("mode", mf.elements.mode.value); fd.set("template", mf.elements.template.value);
  fd.set("allow_flagged", mf.elements.allow_flagged.checked ? "true" : "false");
  fd.set("settings", JSON.stringify(settingsFrom(mf)));
  fd.set("recipients", mf.elements.recipients.files[0]);
  btn.disabled = true;
  out.innerHTML = `<p class="status" role="status">Starting…</p><div class="bar"><i></i></div>`;
  try {
    const job = await (await api("/api/merge", { method: "POST", body: fd })).json();
    const done = await poll(job.id, j => { $(".status", out).textContent = j.message || "Working…"; $(".bar i", out).style.width = `${Math.round(j.progress * 100)}%`; });
    const r = done.result;
    out.innerHTML = `<h2>Mailing ready</h2>
      <p>${r.pages} of ${r.rows} pieces in the PDF, in the same order as the CSV.</p>
      ${r.flagged_rows.length ? `<p class="warn">${r.flagged_rows.length} piece(s) had a line that didn't read back correctly${mf.elements.allow_flagged.checked ? " (included)" : " and were left out"}. Rows: ${r.flagged_rows.map(f => f.row).join(", ")}.</p>` : ""}
      <div class="downloads">
        <a class="ghost button" href="/api/jobs/${job.id}/mailing.pdf">Download the mailing PDF</a>
        <a class="ghost button" href="/api/jobs/${job.id}/manifest.csv">Download the manifest</a>
        <button type="button" class="ghost" id="merge-delete">Delete these files</button>
      </div>`;
    $("#merge-delete").addEventListener("click", async () => { await api(`/api/jobs/${job.id}`, { method: "DELETE" }); out.innerHTML = `<p class="empty">Deleted the mailing files from this computer.</p>`; });
  } catch (err) { out.innerHTML = `<p class="warn"></p>`; $(".warn", out).textContent = err.message; }
  finally { btn.disabled = false; }
});

loadProfiles().catch(e => { $("#people-list").textContent = e.message; });
