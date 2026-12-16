"use strict";
const $ = (s, el = document) => el.querySelector(s);
const $$ = (s, el = document) => [...el.querySelectorAll(s)];
const state = { write: null, env: null, profiles: [], envelopes: null };
const extraPages = [];  // the Write tab's pages after the first: drawn when the writing runs over

// Per-browser conveniences only (look settings, last tab). Never recipient addresses.
const store = {
  get(k, d) { try { return JSON.parse(localStorage.getItem(`hwmimic.${k}`)) ?? d; } catch { return d; } },
  set(k, v) { try { localStorage.setItem(`hwmimic.${k}`, JSON.stringify(v)); } catch {} },
  drop(k) { try { localStorage.removeItem(`hwmimic.${k}`); } catch {} },
};

// ---------- helpers ----------
async function api(path, opts = {}) {
  const res = await fetch(path, opts);
  if (!res.ok) {
    let msg = `${res.status} ${res.statusText}`;
    try {
      const d = (await res.json()).detail;
      msg = typeof d === "string" ? d : Array.isArray(d) ? d.map(x => x.msg).join("; ") : JSON.stringify(d);
    } catch {}
    throw new Error(msg);
  }
  return res;
}
const postJSON = (path, body) => api(path, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) });

async function poll(jobId, onTick) {
  for (;;) {
    const job = await (await api(`/api/jobs/${jobId}`)).json();
    onTick(job);
    if (job.status === "done" || job.status === "cancelled") return job;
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
    align: v("align") ? v("align").value || "left" : "left", natural: v("natural") ? v("natural").checked : true,
    para_gap: num("para_gap", 0.5), fill: v("fill") ? v("fill").checked : true, texture: num("texture", 0.5),
    legibility: num("legibility", 0), neatness: num("neatness", 0), variation: num("variation", 0),
    seed: num("seed", 0),
    page_w: v("page_w") ? num("page_w", null) : null, page_h: v("page_h") ? num("page_h", null) : null,
    margin_l: num("margin_l", 0), margin_t: num("margin_t", 0), ...extra,
  };
}

// Restore a form's look settings from last time, and keep them up to date.
const REMEMBERED = ["legibility", "neatness", "variation", "size_pt", "pen", "spacing", "para_gap", "fill", "texture", "colour", "align", "natural", "box_w", "box_h", "envelope", "mode", "template",
  "paper", "page_w", "page_h", "margin_t", "margin_r", "margin_b", "margin_l", "margins_same"];
function remember(form, key) {
  for (const [n, val] of Object.entries(store.get(`look.${key}`, {}))) {
    const el = form.elements[n];
    if (el && el.type !== "hidden") el.type === "checkbox" ? (el.checked = val) : (el.value = val);
  }
  form.addEventListener("change", () => {
    const out = {};
    for (const n of REMEMBERED) { const el = form.elements[n]; if (el && el.type !== "hidden") out[n] = el.type === "checkbox" ? el.checked : el.value; }
    store.set(`look.${key}`, out);
  });
}

function say(el, text, bad = false) {
  const msg = el.matches(".msg") ? el : $(".msg", el);
  msg.className = bad ? "msg warn" : "msg"; msg.textContent = text;
}

function duration(s) {
  s = Math.max(1, Math.round(s));
  if (s < 90) return plural(s, "second");
  const m = Math.round(s / 60);
  if (m < 90) return plural(m, "minute");
  const h = Math.floor(m / 60), r = m % 60;
  return r ? `${h} h ${r} min` : `${h} hours`;
}
const between = ([lo, hi]) => (duration(lo) === duration(hi) ? `about ${duration(lo)}` : `between ${duration(lo)} and ${duration(hi)}`);
const plural = (n, word) => `${n} ${word}${n === 1 ? "" : "s"}`;
const slugify = s => s.toLowerCase().normalize("NFKD").replace(/[̀-ͯ]/g, "").replace(/[^a-z0-9]+/g, "-").replace(/^-+|-+$/g, "").slice(0, 40).replace(/-+$/, "");

// Files can be dropped anywhere on an upload's area, as if chosen with its button. Only
// files its input accepts are taken (one, unless it takes several); the rest are named.
const hasFiles = e => [...(e.dataTransfer?.types || [])].includes("Files");
function dropZone(zone, input) {
  const takes = f => input.accept.split(",").map(a => a.trim().toLowerCase()).some(a =>
    a.startsWith(".") ? f.name.toLowerCase().endsWith(a) : a.endsWith("/*") ? f.type.startsWith(a.slice(0, -1)) : f.type === a);
  let depth = 0;  // dragenter/dragleave fire for every child crossed
  const off = () => { depth = 0; zone.classList.remove("dropping"); };
  zone.addEventListener("dragenter", e => { if (hasFiles(e) && !input.disabled) { depth++; zone.classList.add("dropping"); } });
  zone.addEventListener("dragleave", () => { if (--depth <= 0) off(); });
  zone.addEventListener("dragover", e => {
    if (!hasFiles(e) || input.disabled) return;
    e.preventDefault();
    e.dataTransfer.dropEffect = "copy";
  });
  zone.addEventListener("drop", e => {
    if (!hasFiles(e) || input.disabled) return;
    e.preventDefault();
    off();
    const all = [...e.dataTransfer.files], fits = all.filter(takes), ok = input.multiple ? fits : fits.slice(0, 1);
    const wrong = all.filter(f => !takes(f)).map(f => f.name), extra = fits.slice(ok.length).map(f => f.name);
    let note = $(".drop-note", zone);
    if (!note) zone.append(note = Object.assign(document.createElement("p"), { className: "hint warn drop-note" }));
    note.textContent = [
      wrong.length ? `${wrong.join(", ")}: ${wrong.length === 1 ? "that kind of file" : "those kinds of file"} can't be used here.` : "",
      extra.length ? `Only one file can be used here, so ${extra.join(", ")} ${extra.length === 1 ? "was" : "were"} left out.` : "",
    ].join(" ").trim();
    note.hidden = !note.textContent;
    if (!ok.length) return;
    const dt = new DataTransfer();
    ok.forEach(f => dt.items.add(f));
    input.files = dt.files;
    input.dispatchEvent(new Event("change", { bubbles: true }));
  });
}
// A file dropped anywhere else would make the browser open it, leaving the page and its work.
window.addEventListener("dragover", e => { if (hasFiles(e) && !e.defaultPrevented) { e.preventDefault(); e.dataTransfer.dropEffect = "none"; } });
window.addEventListener("drop", e => { if (hasFiles(e)) e.preventDefault(); });

function button(cls, text, onClick) {
  const b = Object.assign(document.createElement("button"), { type: "button", className: cls, textContent: text });
  b.addEventListener("click", onClick);
  return b;
}

// ---------- the look: size, pen, spacing, ink, alignment, wobble ----------
const ICON = {
  thin: `<svg viewBox="0 0 20 16" aria-hidden="true"><path d="M2 12C7 3 12 3 18 10" stroke-width="1"/></svg>`,
  thick: `<svg viewBox="0 0 20 16" aria-hidden="true"><path d="M2 12C7 3 12 3 18 10" stroke-width="3.2"/></svg>`,
  smooth: `<svg viewBox="0 0 20 16" aria-hidden="true"><path d="M2 8h16" stroke-width="2.4"/></svg>`,
  rough: `<svg viewBox="0 0 20 16" aria-hidden="true"><path d="M2 8l2-1.4 2 1.6 2-1.8 2 1.4 2-1.6 2 1.8 2-1.4 2 1" stroke-width="2.4"/></svg>`,
  tight: `<svg viewBox="0 0 20 16" aria-hidden="true"><path d="M3 6.5h14M3 9.5h14"/></svg>`,
  loose: `<svg viewBox="0 0 20 16" aria-hidden="true"><path d="M3 2.5h14M3 13.5h14"/></svg>`,
  left: `<svg viewBox="0 0 16 16" aria-hidden="true"><path d="M2 3h12M2 6.5h7M2 10h12M2 13.5h7"/></svg>`,
  centre: `<svg viewBox="0 0 16 16" aria-hidden="true"><path d="M2 3h12M4.5 6.5h7M2 10h12M4.5 13.5h7"/></svg>`,
  right: `<svg viewBox="0 0 16 16" aria-hidden="true"><path d="M2 3h12M7 6.5h7M2 10h12M7 13.5h7"/></svg>`,
};
const INKS = [["#1f3a8a", "Blue-black"], ["#2147c4", "Blue"], ["#1a1a1a", "Black"]];
const SHOW = {
  percent: v => Math.round(v * 100) + "%",
  pt: v => `${v} pt`, pen: v => (v < 0.3 ? "Fine" : v < 0.7 ? "Medium" : "Bold"), x: v => `${Number(v).toFixed(1)}×`,
  gap: v => (Number(v) === 0 ? "None" : `${Number(v).toFixed(1)} line${Number(v) === 1 ? "" : "s"}`),
  rough: v => (v < 0.1 ? "Smooth" : v < 0.4 ? "Light" : v < 0.75 ? "Medium" : "Rough"),
};

function lookTools({ size = 14, sizeRange = [8, 36], spacing = true, spacingClass = "", align = true, paragraphs = false }) {
  const tool = (cap, out, body, cls = "") => `<div class="tool ${cls}"><span class="cap">${cap} ${out}</span>${body}</div>`;
  return [
    tool("Size", `<output data-for="size_pt" data-show="pt"></output>`,
      `<div class="slide"><span class="glyph small" aria-hidden="true">A</span><input name="size_pt" type="range" min="${sizeRange[0]}" max="${sizeRange[1]}" step="0.5" value="${size}" aria-label="Writing size"><span class="glyph big" aria-hidden="true">A</span></div>`),
    tool("Pen", `<output data-for="pen" data-show="pen"></output>`,
      `<div class="slide">${ICON.thin}<input name="pen" type="range" min="0" max="1" step="0.05" value="0.5" aria-label="Pen thickness">${ICON.thick}</div>`),
    `<div class="refinement">
      <div class="refine-header"><strong>Refine handwriting</strong>
        <button type="button" class="linkish compare-hand">Original</button>
      </div>
      ${[
        ["legibility", "Legibility", "Bring out faint strokes and protect small loops."],
        ["neatness", "Neatness", "Level the baseline and even out word gaps."],
        ["variation", "Natural variation", "Vary letter height, rhythm and baseline within a line."],
      ].map(([name, title, hint]) => tool(title, `<output data-for="${name}" data-show="percent"></output>`,
        `<div class="slide"><input name="${name}" type="range" min="0" max="1" step="0.05" value="0"
            aria-label="${title}" aria-description="${hint}"></div><small>${hint}</small>`)).join("")}
      <div class="refine-actions">
        <button type="button" class="chip" data-refine="0.65,0.45,0.35">Everyday</button>
        <button type="button" class="chip" data-refine="0.8,0.85,0.15">Careful</button>
        <button type="button" class="chip" data-refine="0.35,0.15,0.85">Relaxed</button>
      </div>
    </div>`,
    tool("Texture", `<output data-for="texture" data-show="rough"></output>`,
      `<div class="slide">${ICON.smooth}<input name="texture" type="range" min="0" max="1" step="0.05" value="0.5" aria-label="Roughness of the pen's edges">${ICON.rough}</div>`),
    spacing ? tool("Line spacing", `<output data-for="spacing" data-show="x"></output>
      <button type="button" class="linkish own-spacing" hidden title="Back to the line and paragraph spacing measured from this font's letter">font's own</button>`,
      `<div class="slide">${ICON.tight}<input name="spacing" type="range" min="1" max="3" step="0.1" value="1.6" aria-label="Line spacing">${ICON.loose}</div>`, spacingClass) : "",
    paragraphs ? tool("Gap between paragraphs", `<output data-for="para_gap" data-show="gap"></output>`,
      `<div class="slide">${ICON.tight}<input name="para_gap" type="range" min="0" max="3" step="0.1" value="0.5" aria-label="Gap between paragraphs, in lines">${ICON.loose}</div>`, spacingClass) : "",
    paragraphs ? tool("Even line ends", "", `<label class="switch" title="Stretch each line to the right edge, except the last line of a paragraph"><input name="fill" type="checkbox" checked aria-label="Even line ends"><span aria-hidden="true"></span></label>`, spacingClass) : "",
    tool("Ink", "", `<div class="swatches">${INKS.map(([c, n]) =>
      `<button type="button" class="swatch" data-colour="${c}" style="--c:${c}" title="${n}" aria-label="${n} ink"></button>`).join("")}
      <label class="swatch custom" title="Any other colour"><input name="colour" type="color" value="#1f3a8a" aria-label="Another ink colour"></label></div>`),
    align ? tool("Align", "", `<div class="seg">${["left", "centre", "right"].map(a =>
      `<label title="Align ${a}"><input type="radio" name="align" value="${a}"${a === "left" ? " checked" : ""} aria-label="Align ${a}">${ICON[a]}</label>`).join("")}</div>`) : "",
    tool("Line tilt & drift", "", `<label class="switch" title="Each line tilts and drifts a little, as real handwriting does"><input name="natural" type="checkbox" checked aria-label="Line tilt and drift"><span aria-hidden="true"></span></label>`),
  ].join("");
}

function bindLook(form) {
  $$("output[data-for]", form).forEach(o => {
    const input = form.elements[o.dataset.for];
    const show = () => { o.value = SHOW[o.dataset.show](input.value); };
    input.addEventListener("input", show); show();
  });
  const controls = ["legibility", "neatness", "variation"].map(name => form.elements[name]);
  const compare = $(".compare-hand", form);
  let restore = null;
  function apply(values) {
    controls.forEach((el, i) => {
      el.value = values[i];
      el.dispatchEvent(new Event("input", { bubbles: true }));
    });
    controls[0].dispatchEvent(new Event("change", { bubbles: true }));
  }
  // Compare by changing the actual settings, so export always matches the preview.
  compare.addEventListener("click", () => {
    if (restore) {
      const previous = restore;
      restore = null;
      apply(previous);
    } else if (controls.some(el => Number(el.value))) {
      restore = controls.map(el => el.value);
      apply([0, 0, 0]);
    }
    compare.textContent = restore ? "Restore" : "Original";
  });
  const resetCompare = () => { restore = null; compare.textContent = "Original"; };
  controls.forEach(el => el.addEventListener("input", e => { if (e.isTrusted) resetCompare(); }));
  $$("[data-refine]", form).forEach(b => b.addEventListener("click", () => {
    resetCompare();
    apply(b.dataset.refine.split(","));
  }));
  const colour = form.elements.colour, swatches = $$(".swatch[data-colour]", form);
  const sync = () => {
    const c = colour.value.toLowerCase();
    swatches.forEach(b => b.setAttribute("aria-pressed", String(b.dataset.colour === c)));
    const custom = $(".swatch.custom", form);
    custom.classList.toggle("on", !swatches.some(b => b.dataset.colour === c));
    custom.style.setProperty("--c", c);
  };
  swatches.forEach(b => b.addEventListener("click", () => {
    colour.value = b.dataset.colour;
    for (const type of ["input", "change"]) colour.dispatchEvent(new Event(type, { bubbles: true }));
  }));
  colour.addEventListener("input", sync); sync();
}

// ---------- tabs ----------
const currentTab = () => ($(".tab[aria-selected=true]") || {}).dataset?.tab;
function showTab(name) {
  $$(".tab").forEach(t => t.setAttribute("aria-selected", String(t.dataset.tab === name)));
  $$(".pane").forEach(p => { p.hidden = p.id !== `pane-${name}`; });
  history.replaceState(null, "", `#${name}`);
  syncBanner();
  if (name === "write") { fitScale(true); drawCanvas(); }
}
$$(".tab").forEach(t => t.addEventListener("click", () => showTab(t.dataset.tab)));
window.addEventListener("hashchange", () => { const t = location.hash.slice(1); if ($(`.tab[data-tab="${t}"]`)) showTab(t); });
document.addEventListener("click", e => { const g = e.target.closest("[data-goto]"); if (g) showTab(g.dataset.goto); });

// ---------- which font ----------
const profile = () => $("#profile").value;
const ready = () => state.profiles.filter(p => p.ready);
const syncBanner = () => { $("#no-fonts").hidden = ready().length > 0 || ["fonts", "refine"].includes(currentTab()); };

async function loadProfiles(select) {
  state.profiles = await (await api("/api/profiles")).json();
  const sel = $("#profile"), keep = select || sel.value || store.get("profile", "");
  sel.innerHTML = "";
  if (!ready().length) sel.append(new Option("No fonts yet", ""));
  for (const p of state.profiles) {
    const o = new Option(p.name + (p.ready ? "" : " (not usable yet)"), p.slug);
    o.disabled = !p.ready; sel.append(o);
  }
  const pick = [...sel.options].find(o => o.value === keep && !o.disabled) || [...sel.options].find(o => !o.disabled);
  if (pick) sel.value = pick.value;
  sel.disabled = !ready().length;
  if (profile() && store.get("spacing.font") !== profile()) applyFontSpacing(); else syncOwnSpacing();
  renderFonts(); syncBanner(); syncReplace(); markStale(); syncRun();
}
function useFont(slug) {
  $("#profile").value = slug; store.set("profile", slug);
  applyFontSpacing();
  renderFonts(); markStale(); checkSoon();
}
$("#profile").addEventListener("change", () => useFont(profile()));

// Each font starts at its writer's own line spacing and paragraph gap, measured from their
// letter; a font without one starts at the usual spacing. Moving the sliders afterwards is
// remembered as usual until the font is changed.
const USUAL_SPACING = { spacing: 1.6, para_gap: 0.5 };
const fontOf = slug => state.profiles.find(p => p.slug === slug);
function fontSpacing(slug) {
  const own = fontOf(slug)?.spacing || {};
  return { spacing: own.line_spacing ?? USUAL_SPACING.spacing, para_gap: own.para_gap ?? USUAL_SPACING.para_gap };
}
function applyFontSpacing() {
  const want = fontSpacing(profile());
  for (const form of [wf, mf]) {
    for (const [n, v] of Object.entries(want)) {
      const el = form.elements[n];
      if (!el || Number(el.value) === v) continue;
      el.value = v;
      el.dispatchEvent(new Event("input", { bubbles: true }));  // the readout, and a fresh layout
    }
    form.dispatchEvent(new Event("change"));  // remembered for next time
  }
  store.set("spacing.font", profile());
  syncOwnSpacing();
}
function syncOwnSpacing() {
  const own = Object.keys(fontOf(profile())?.spacing || {}).length > 0, want = fontSpacing(profile());
  for (const form of [wf, mf]) {
    const b = $(".own-spacing", form);
    if (b) b.hidden = !own || Object.entries(want).every(([n, v]) => !form.elements[n] || Number(form.elements[n].value) === v);
  }
}
document.addEventListener("click", e => { if (e.target.closest(".own-spacing")) applyFontSpacing(); });
document.addEventListener("input", e => { if (["spacing", "para_gap"].includes(e.target.name)) syncOwnSpacing(); });

// ---------- fonts ----------
function renderFonts() {
  const ul = $("#font-list");
  ul.innerHTML = "";
  if (!state.profiles.length) {
    ul.innerHTML = `<li class="meta">No fonts yet. Make the first one with the form on the right.</li>`;
    return;
  }
  state.profiles.forEach(p => ul.append(fontCard(p)));
}

function fontCard(p) {
  const li = Object.assign(document.createElement("li"), { className: `person${p.slug === profile() ? " current" : ""}` });
  li.innerHTML = `<div class="person-head"><strong></strong>${p.slug === profile() ? `<span class="badge ok">In use</span>`
      : p.ready ? "" : `<span class="badge warn">Not usable yet</span>`}</div>
    ${p.sample_line ? `<img alt="" src="/api/profiles/${p.slug}/lines/${p.sample_line}.png">` : ""}
    <p class="meta lines"></p><p class="meta spacing"></p><div class="actions"></div><p class="msg" role="status"></p>`;
  $("strong", li).textContent = p.name;
  $(".lines", li).textContent = !p.lines ? "No sample lines, so this font can't write yet."
    : p.scored ? `${p.lines} sample lines, ${p.usable} of them good to copy from.`
    : `${p.lines} sample lines, not checked yet. Checking finds the lines that copy best and takes a few minutes.`;
  const own = p.spacing || {};
  $(".spacing", li).textContent = own.line_spacing === undefined
    ? "Spacing: the usual, as no letter of theirs has been measured."
    : `Spacing from their letter: lines ${SHOW.x(own.line_spacing)}, ${own.para_gap === undefined
      ? "no paragraph gap shown" : own.para_gap === 0 ? "no gap between paragraphs" : `${SHOW.gap(own.para_gap)} between paragraphs`}.`;
  const acts = $(".actions", li);
  if (p.ready && p.slug !== profile()) acts.append(button("ghost", "Use this font", () => { useFont(p.slug); showTab("write"); }));
  if (p.lines) acts.append(checkLinesButton(p, li));
  acts.append(measureSpacingButton(p, li));
  return li;
}

function measureSpacingButton(p, li) {
  const label = p.spacing?.line_spacing === undefined ? "Measure the spacing from a letter" : "Measure the spacing again";
  const pick = Object.assign(document.createElement("input"), { type: "file", accept: "application/pdf,.pdf,image/*", hidden: true });
  const b = button("linkish", label, () => pick.click());
  pick.addEventListener("change", async () => {
    if (!pick.files.length) return;
    b.disabled = true; b.textContent = "Measuring…";
    const fd = new FormData(); fd.set("pdf", pick.files[0]);
    try {
      await api(`/api/profiles/${p.slug}/spacing`, { method: "POST", body: fd });
      await loadProfiles();
      if (p.slug === profile()) applyFontSpacing();
    } catch (e) { b.disabled = false; b.textContent = label; say(li, e.message, true); }
  });
  li.append(pick);
  return b;
}

function checkLinesButton(p, li) {
  const b = button("linkish", p.scored ? "Check the sample lines again" : "Check the sample lines", async () => {
    b.disabled = true;
    try {
      const job = await (await api(`/api/profiles/${p.slug}/score`, { method: "POST" })).json();
      await poll(job.id, j => { b.textContent = j.status === "queued" ? "Waiting for the writer to be free…" : `Checking… ${Math.round(j.progress * 100)}%`; });
      await loadProfiles();
    } catch (e) { b.disabled = false; b.textContent = "Check the sample lines"; say(li, e.message, true); }
  });
  return b;
}

// ---------- make a font ----------
const af = $("#add-form"), ae = af.elements;
const LETTER_LINES = $("#letter-lines").innerHTML;

function syncSource() {
  const letter = ae.source.value === "letter";
  $$(".src-letter", af).forEach(el => { el.hidden = !letter; });
  $$(".src-form", af).forEach(el => { el.hidden = letter; });
}
function syncReplace() {
  const taken = state.profiles.find(p => p.slug === slugify(ae.name.value));
  $("#replace").hidden = !taken;
  if (!taken) ae.force.checked = false;
  else $("#replace span").textContent = `There's already a font called ${taken.name}. Tick to replace it.`;
}
function resetAddForm() {
  af.reset();
  $("#letter-lines").innerHTML = LETTER_LINES;
  letters.length = 0;
  $(".picked", af).textContent = "";
  $$(".drop-note", af).forEach(n => { n.hidden = true; });
  syncSource(); syncReplace(); syncLetterPicker();
}
$$('input[name="source"]', af).forEach(r => r.addEventListener("change", syncSource));
dropZone(ae.pdf.closest(".step"), ae.pdf);
dropZone(ae.image.closest(".step"), ae.image);
ae.image.addEventListener("change", () => {  // say which photo was dropped: a bare file input is easy to miss
  $(".picked", ae.image.closest(".step")).textContent = ae.image.files[0] ? `Using ${ae.image.files[0].name}.` : "";
});
ae.name.addEventListener("input", () => {
  const remembered = store.get("forms", {})[ae.name.value.trim().toLowerCase()];
  if (remembered && !ae.local_words.value) ae.local_words.value = remembered;
  syncReplace();
});

$("#download-form").addEventListener("click", async () => {
  const name = ae.name.value.trim();
  if (!name) { say(af, "Type the font's name first: it's printed on the sheet.", true); ae.name.focus(); return; }
  const forms = store.get("forms", {});
  forms[name.toLowerCase()] = ae.local_words.value;  // so the upload later uses the same place names
  store.set("forms", forms);
  const fd = new FormData(); fd.set("name", name); fd.set("local_words", ae.local_words.value);
  try {
    saveBlob(await (await api("/api/form", { method: "POST", body: fd })).blob(), `sample-sheet-${slugify(name) || "font"}.pdf`);
    say(af, "Sample sheet downloaded. Print it, have it filled in, then come back with a photo or scan.");
  } catch (e) { say(af, e.message, true); }
});

// A font can learn from several letters: each one chosen is read and listed under its own name,
// and they're sent in that order, which is how the server numbers their lines.
const letters = [];  // the File of each letter listed, in order; null once removed
ae.pdf.addEventListener("change", async () => {
  const box = $("#letter-lines"), added = [...ae.pdf.files];
  ae.pdf.value = "";  // so the same file can be chosen again, and "Add another" starts afresh
  if (!added.length) return;
  if (!$(".letters", box)) {
    box.innerHTML = `<p class="hint">Check every reading against its picture and correct any mistakes: the font learns from these, so they must match exactly. Tick Skip for anything that isn't handwriting, like a printed letterhead or a signature.</p>
      <div class="letters"></div>
      <div class="reading" role="status"></div>
      <details class="paste"><summary>Or paste the letters' text instead</summary>
        <textarea rows="6" aria-label="The letters' text, one line per row"></textarea>
        <button type="button" class="ghost">Fill in the lines</button><p class="msg"></p></details>`;
    $(".paste button", box).addEventListener("click", pasteLetterText);
  }
  const reading = $(".reading", box);
  reading.innerHTML = `<p class="status">Finding the lines of handwriting…</p><div class="bar"><i></i></div>`;
  ae.pdf.disabled = true;
  const fd = new FormData();
  added.forEach(f => fd.append("pdf", f));
  try {
    const job = await (await api("/api/letter/lines", { method: "POST", body: fd })).json();
    const done = await poll(job.id, j => {
      $(".status", reading).textContent = j.status === "queued" ? "Waiting for the writer to finish another job…" : j.message || "Reading the letter…";
      $(".bar i", reading).style.width = `${Math.round(j.progress * 100)}%`;
    });
    reading.innerHTML = "";
    added.forEach((f, k) => showLetter(f, done.result.lines.filter(l => l.file === k)));
  } catch (e) { reading.innerHTML = `<p class="warn"></p>`; $(".warn", reading).textContent = e.message; }
  finally { ae.pdf.disabled = false; syncLetterPicker(); }
});

function syncLetterPicker() {
  const n = letters.filter(Boolean).length;
  $(".letter-pick", af).textContent = n ? "Add another letter" : "Choose the letter";
  $(".letter-count", af).textContent = n > 1 ? `${n} letters, ${plural($$("#letter-lines li").length, "line")} in all.` : "";
}

function showLetter(file, lines) {
  const n = letters.push(file) - 1;
  const sec = Object.assign(document.createElement("section"), { className: "letter" });
  sec.dataset.n = n;
  sec.innerHTML = `<h4><span class="name"></span> <span class="hint"></span>
    <button type="button" class="linkish remove">Remove</button></h4><ol class="letter-lines"></ol>`;
  $(".name", sec).textContent = file.name;
  $(".hint", sec).textContent = plural(lines.length, "line");
  $(".remove", sec).addEventListener("click", () => { letters[n] = null; sec.remove(); syncLetterPicker(); });
  const ol = $("ol", sec);
  lines.forEach((l, i) => {
    const li = document.createElement("li");
    li.innerHTML = `<img alt=""><input type="text"><label class="check"><input type="checkbox"> Skip</label>`;
    $("img", li).src = l.image;
    const text = $("input[type=text]", li);
    text.setAttribute("aria-label", `What line ${i + 1} of ${file.name} says`);
    text.value = l.guess;
    text.placeholder = l.guess ? "" : "Couldn't read this line: type what it says";
    text.addEventListener("input", () => li.classList.add("corrected"), { once: true });
    $("input[type=checkbox]", li).addEventListener("change", e => { li.classList.toggle("skipped", e.target.checked); });
    ol.append(li);
  });
  $("#letter-lines .letters").append(sec);
}

function pasteLetterText() {
  const box = $("#letter-lines");
  const texts = $(".paste textarea", box).value.split("\n").map(t => t.trim()).filter(Boolean);
  const inputs = $$("li:not(.skipped) input[type=text]", box);
  inputs.forEach((inp, i) => { if (texts[i] !== undefined) inp.value = texts[i]; });
  say($(".paste", box), texts.length === inputs.length ? "Filled in. Check each line matches its picture."
    : `You pasted ${plural(texts.length, "line")} for ${plural(inputs.length, "line")} of handwriting, so check they line up.`, texts.length !== inputs.length);
}

af.addEventListener("submit", async e => {
  e.preventDefault();
  const letter = ae.source.value === "letter", btn = $("button[type=submit]", af), name = ae.name.value.trim();
  const fd = new FormData();
  fd.set("name", name); fd.set("slug", slugify(name));
  fd.set("force", ae.force.checked ? "true" : "false");
  if (letter) {
    const secs = $$("#letter-lines section.letter");
    if (!secs.length) return say(af, "Choose the scanned or photographed letter, then check what each line says.", true);
    const texts = [], skip = [];
    let at = 0;  // lines are numbered across the letters, in the order they're sent
    for (const sec of secs) {
      fd.append("pdf", letters[sec.dataset.n]);
      for (const [i, li] of $$("li", sec).entries()) {
        const text = $("input[type=text]", li);
        if (li.classList.contains("skipped")) skip.push(at + i);
        else if (!text.value.trim()) {
          text.focus();
          return say(af, `Type what line ${i + 1} of ${letters[sec.dataset.n].name} says, or tick Skip.`, true);
        } else texts.push(text.value.trim());
      }
      at += $$("li", sec).length;
    }
    fd.set("transcript", texts.join("\n"));
    fd.set("exclude", skip.join(" "));
  } else {
    if (!ae.image.files.length) return say(af, "Choose the photo or scan of the filled-in sample sheet.", true);
    fd.set("image", ae.image.files[0]);
    fd.set("local_words", ae.local_words.value);
  }
  btn.disabled = true; say(af, "Learning the handwriting…");
  try {
    const r = await (await api(letter ? "/api/profiles/from-letter" : "/api/profiles/from-form", { method: "POST", body: fd })).json();
    resetAddForm();
    await loadProfiles(r.slug);
    useFont(r.slug);
    say(af, `Made the font ${name} from ${plural(r.lines, "sample line")}. It's now the font in use. Checking its sample lines (in the list) can improve the likeness.`);
  } catch (err) { say(af, err.message, true); }
  finally { btn.disabled = false; }
});

// ---------- writing a piece (Write and Envelope tabs) ----------
const wf = $("#write-form"), ef = $("#env-form");
const FONT_CHANGED = "You've picked a different font since this was written.";
const kinds = {
  write: {
    form: wf, sheet: $("#sheet-write"), result: $("#result-write"), file: "handwriting",
    start: () => postJSON("/api/write", { profile: profile(), text: wf.elements.text.value, settings: settingsFrom(wf) }),
    sig: () => [profile(), wf.elements.text.value, wf.elements.box_w.value, wf.elements.size_pt.value],
    why: [FONT_CHANGED, "You've changed the text since this was written.", "The writing area is a different width now (paper or margins), so the text needs wrapping again.",
      "The writing is a different size now, so the lines no longer fill the width: write it again to wrap the text to the new size."],
  },
  env: {
    form: ef, sheet: $("#sheet-env"), result: $("#result-env"), file: "envelope",
    start: () => postJSON("/api/envelope", {
      profile: profile(), name_lines: [ef.elements.name.value], street_lines: [ef.elements.a1.value, ef.elements.a2.value],
      town: ef.elements.town.value, postcode: ef.elements.postcode.value, envelope: ef.elements.envelope.value,
      settings: settingsFrom(ef),
    }),
    sig: () => [profile(), ["name", "a1", "a2", "town", "postcode"].map(n => ef.elements[n].value).join("\n"), ef.elements.envelope.value],
    why: [FONT_CHANGED, "You've changed the address since this was written.", "You've picked a different envelope size since this was written."],
  },
};

function markStale() {
  for (const [kind, k] of Object.entries(kinds)) {
    const was = state[kind]?.sig, now = k.sig(), i = was ? was.findIndex((v, j) => v !== now[j]) : -1;
    const banner = $(".stale", k.form);
    banner.hidden = i < 0;
    if (i >= 0) $(".why", banner).textContent = k.why[i];
  }
}

function setBusy(kind, on) {
  const k = kinds[kind];
  $$(".controls button", k.form).forEach(b => { b.disabled = on; });
  k.sheet.classList.toggle("busy", on);
  if (kind === "write") {
    for (const page of pageEls()) { page.classList.toggle("busy", on); $(".lines", page).inert = on; }
    if (on) $(".takebar", cv).hidden = true;
  }
  if (on) {
    k.result.innerHTML = `<p class="status" role="status"><span class="what">Starting…</span> <span class="time"></span></p><div class="bar busy"><i></i></div>`;
  }
}

function showSvg(kind, data) {
  if (kind === "write") { setPages(data.pages); return; }
  placeOnEnvelope(kinds.env.sheet, data);
}

// Put a written address block (page and box in mm) on an envelope drawn on screen.
function placeOnEnvelope(env, data) {
  const p = data.page, addr = $(".addr", env);
  env.style.aspectRatio = `${p.w} / ${p.h}`;
  addr.classList.remove("guide");
  Object.assign(addr.style, {
    left: `${(p.x / p.w) * 100}%`, top: `${(p.y / p.h) * 100}%`,
    width: `${(data.box.w / p.w) * 100}%`, height: `${(data.box.h / p.h) * 100}%`, fontSize: "",
  });
  addr.innerHTML = data.pages[0].svg;
}

async function render(kind) {
  const piece = state[kind], token = Symbol();
  piece.latestRender = token;
  const data = await (await postJSON(`/api/jobs/${piece.job}/render`, settingsFrom(kinds[kind].form))).json();
  if (state[kind] !== piece || piece.latestRender !== token) return data;
  if (kind === "write") { showPiece(data); return data; }
  showSvg(kind, data);
  $(".overflow", kinds[kind].result)?.toggleAttribute("hidden", !data.overflow);
  return data;
}

async function runWrite(kind, how = "write") {
  const k = kinds[kind];
  if (!profile()) {
    k.result.innerHTML = `<p class="warn">Choose a handwriting font first. If there are none, make one on the Fonts tab.</p>`;
    return;
  }
  if (how === "again") k.form.elements.seed.value = Number(k.form.elements.seed.value) + 1;
  const sig = how === "retry" ? state[kind].sig : k.sig();
  if (kind === "write" && how !== "retry") lines.sel = -1;
  setBusy(kind, true);
  try {
    const started = how === "retry" ? await api(`/api/jobs/${state[kind].job}/retry`, { method: "POST" }) : await k.start();
    const job = await started.json();
    const done = await poll(job.id, j => {
      $(".what", k.result).textContent = j.status === "queued" ? "Waiting for the writer to finish another job…" : j.message || "Working…";
      $(".time", k.result).textContent = j.elapsed >= 2 ? `(${Math.round(j.elapsed)} s)` : "";
    });
    const piece = done.result?.piece || job.id;  // a new take keeps the piece's own id
    state[kind] = { job: piece, sig };
    if (kind === "write") store.set("piece.write", piece);
    const data = await (await postJSON(`/api/jobs/${piece}/render`, settingsFrom(k.form))).json();
    if (kind === "write") showPiece(data, how === "retry");
    else { renderResult(kind, data, how === "retry"); showSvg(kind, data); }
    $(".again", k.form).hidden = false;
  } catch (e) {
    k.result.innerHTML = `<p class="warn"></p>`; $(".warn", k.result).textContent = e.message;
  } finally { setBusy(kind, false); markStale(); }
}

function renderResult(kind, data, afterRetry) {
  const k = kinds[kind], box = k.result, n = data.lines.length, bad = data.lines.filter(l => l.flagged);
  box.innerHTML = `
    <div class="check-summary ${bad.length ? "warn" : "ok"}"><p class="headline"></p><ul class="flags"></ul></div>
    <p class="warn overflow" hidden>The writing runs outside the box. Drag the box bigger or make the size smaller. If you make it wider, press <b>Write it</b> again so the text wraps to the new width.</p>
    ${kind === "write" ? `<p class="fit-row"><button type="button" class="linkish fit" hidden></button></p>` : ""}
    <div class="downloads">
      <button type="button" class="dl" data-fmt="pdf"><b>Download PDF</b><span>For printing or the mailing house</span></button>
      <button type="button" class="dl" data-fmt="svg"><b>Download SVG</b><span>For Canva and other design tools</span></button>
      <button type="button" class="dl" data-fmt="png"><b>Download PNG</b><span>An image with a see-through background</span></button>
    </div>
    <p class="msg" role="status"></p>`;
  $(".overflow", box).hidden = !data.overflow;
  const head = $(".headline", box);
  if (!bad.length) {
    head.textContent = `${n === 1 ? "The line reads" : `All ${n} lines read`} back correctly${afterRetry ? " now" : ""}.`;
  } else {
    head.textContent = `${bad.length === n ? (n === 1 ? "The line" : `All ${n} lines`) : `${bad.length} of ${n} lines`} didn't read back as written, so ${bad.length === 1 ? "it" : "each"} may have a missing or wrong letter${afterRetry ? ", even after rewriting" : ""}:`;
    for (const l of bad) {
      const li = document.createElement("li");
      li.textContent = `“${l.text}” was read as “${l.recognized || "nothing"}”`;
      $(".flags", box).append(li);
    }
    const acts = Object.assign(document.createElement("div"), { className: "actions" });
    acts.append(button("primary", bad.length === 1 ? "Rewrite that line" : `Rewrite those ${bad.length} lines`, () => runWrite(kind, "retry")));
    acts.insertAdjacentHTML("beforeend", `<span class="hint">The lines that read back correctly are kept.</span>`);
    $(".check-summary", box).append(acts);
    $(".downloads", box).insertAdjacentHTML("beforebegin",
      `<label class="check"><input type="checkbox" class="anyway"> I've checked the writing and it's right: allow downloads anyway</label>`);
  }
  const dls = $$("button[data-fmt]", box), anyway = $(".anyway", box);
  const syncDl = () => dls.forEach(b => { b.disabled = !!anyway && !anyway.checked; });
  anyway?.addEventListener("change", syncDl); syncDl();
  dls.forEach(b => b.addEventListener("click", async () => {
    try {
      const res = await postJSON(`/api/jobs/${state[kind].job}/export`, { fmt: b.dataset.fmt, settings: settingsFrom(k.form), allow_flagged: !!anyway?.checked });
      saveBlob(await res.blob(), `${k.file}.${b.dataset.fmt}`);
    } catch (e) { say(box, e.message, true); }
  }));
}

for (const [kind, k] of Object.entries(kinds)) {
  $(".look", k.form).innerHTML = kind === "write" ? lookTools({ paragraphs: true }) : lookTools({ size: 16, sizeRange: [10, 30], spacing: false, align: false });
  remember(k.form, kind);
  bindLook(k.form);
  k.form.addEventListener("submit", e => { e.preventDefault(); runWrite(kind); });
  $(".again", k.form).addEventListener("click", () => runWrite(kind, "again"));
  $(".rewrite", k.form).addEventListener("click", () => runWrite(kind));
  k.form.addEventListener("input", markStale);
  let t;
  $$(".look input", k.form).forEach(el => el.addEventListener("input", () => {
    if (!state[kind]) return;
    if (el.name === "colour") (kind === "write" ? pageEls() : [k.sheet]).forEach(page => $$("svg path", page).forEach(path => path.setAttribute("fill", el.value)));
    clearTimeout(t);
    t = setTimeout(() => render(kind).catch(() => {}), 120);
  }));
}
wf.elements.text.addEventListener("keydown", e => {
  if (e.key === "Enter" && (e.ctrlKey || e.metaKey)) { e.preventDefault(); wf.requestSubmit(); }
});

// ---------- the Write tab's page: paper and margins, drawn to scale with rulers ----------
const cv = $("#canvas-write"), OFF = 16, RULER = 24;
const canvas = { scale: 0 };
const PAPERS = { a6l: [148, 105], a6p: [105, 148], a5: [148, 210], a4: [210, 297], slip: [210, 99] };
const SIDES = ["margin_t", "margin_r", "margin_b", "margin_l"];
const mmOf = n => Math.max(0, Number(wf.elements[n].value) || 0);
const clampPage = v => Math.round(Math.min(600, Math.max(20, v)));
const pageSize = () => ({ w: clampPage(mmOf("page_w") || 148), h: clampPage(mmOf("page_h") || 210) });
const margins = () => ({ t: mmOf("margin_t"), r: mmOf("margin_r"), b: mmOf("margin_b"), l: mmOf("margin_l") });
const tidy = v => String(Math.round(v * 10) / 10);

// The writing area is the paper less its margins; the text wraps to its width.
function syncArea() {
  const p = pageSize(), m = margins(), w = p.w - m.l - m.r, h = p.h - m.t - m.b;
  wf.elements.box_w.value = tidy(Math.max(10, w));
  wf.elements.box_h.value = tidy(Math.max(10, h));
  const note = $(".area-note", wf), cramped = w < 10 || h < 10;
  note.textContent = cramped ? "The margins leave almost no room to write. Make them smaller." : `Writing area ${tidy(w)} × ${tidy(h)} mm.`;
  note.classList.toggle("warn", cramped);
}

function setPage(k, mm) {
  wf.elements[k === "w" ? "page_w" : "page_h"].value = clampPage(mm);
  matchPaper();
  syncArea();
}
// Name the paper when its size is a known one, else call it custom.
function matchPaper() {
  const { w, h } = pageSize();
  wf.elements.paper.value = Object.keys(PAPERS).find(k => PAPERS[k][0] === w && PAPERS[k][1] === h) || "custom";
}

let pageTyping;
function pageChanged(now = false) {
  syncArea(); fitScale(); drawCanvas(); markStale();
  clearTimeout(pageTyping);
  pageTyping = setTimeout(() => { if (state.write) render("write").catch(() => {}); }, now ? 0 : 300);
}
wf.elements.paper.addEventListener("change", () => {
  const size = PAPERS[wf.elements.paper.value];
  if (size) [wf.elements.page_w.value, wf.elements.page_h.value] = size;
  pageChanged(true);
});
for (const n of ["page_w", "page_h"]) wf.elements[n].addEventListener("input", () => { matchPaper(); pageChanged(); });
for (const n of SIDES) {
  wf.elements[n].addEventListener("input", () => {
    if (wf.elements.margins_same.checked) SIDES.forEach(o => { if (o !== n) wf.elements[o].value = wf.elements[n].value; });
    pageChanged();
  });
}
wf.elements.margins_same.addEventListener("change", () => {
  if (wf.elements.margins_same.checked) SIDES.forEach(o => { wf.elements[o].value = wf.elements.margin_t.value; });
  pageChanged(true);
});
syncArea();

// Zoom so the page fits comfortably; only re-zoom when it no longer fits or has become tiny.
// A zoom the user chose stays until they press Fit page.
function fitScale(force = false) {
  if (canvas.zoomed) return;
  const stage = $(".stage", cv), availW = stage.clientWidth - OFF - 56;
  if (availW <= 0) return;
  const { w, h } = pageSize(), availH = Math.max(260, window.innerHeight * 0.65), s = canvas.scale;
  if (force || !s || w * s > availW || h * s > availH || w * s < availW * 0.25) {
    canvas.scale = Math.max(0.5, Math.min(availW / w, availH / h, 6) * 0.85);
  }
}

// The pages on the desk: the first (with the handles for resizing) and any the writing runs on to.
const PAGE_GAP = 28;
const pageEls = () => [kinds.write.sheet, ...extraPages];

// Show the writing's pages: draw each one's ink, adding or taking away pages after the first.
function setPages(pages) {
  while (extraPages.length < pages.length - 1) {
    const el = Object.assign(document.createElement("div"), { className: "box extra" });
    el.innerHTML = `<div class="area"><div class="ink"></div><div class="lines" role="group" aria-label="Written lines: choose one to see its takes"></div></div>`;
    $(".stage", cv).insertBefore(el, bar);
    extraPages.push(el);
  }
  while (extraPages.length > pages.length - 1) extraPages.pop().remove();
  pageEls().forEach((el, k) => { $(".ink", el).innerHTML = pages[k].svg; });
  fitScale(); drawCanvas();
}

// Zoom levels as a share of the real size on screen (CSS pixels are 96 to the inch).
const PX_MM = 96 / 25.4, ZOOMS = [0.25, 0.33, 0.5, 0.67, 0.75, 0.9, 1, 1.25, 1.5, 2, 3, 4, 5];
const zoombar = $(".zoombar", wf), desk = cv.closest(".desk");

// Zoom to `scale` px per mm, keeping the page point under (x, y) on screen where it was.
function zoomTo(scale, x, y) {
  const page = kinds.write.sheet, before = page.getBoundingClientRect(), s0 = canvas.scale;
  if (x === undefined) { const d = desk.getBoundingClientRect(); x = d.left + d.width / 2; y = d.top + d.height / 2; }
  canvas.scale = Math.min(ZOOMS.at(-1), Math.max(ZOOMS[0], scale / PX_MM)) * PX_MM;
  canvas.zoomed = true;
  drawCanvas();
  const after = page.getBoundingClientRect(), k = canvas.scale / s0;
  desk.scrollLeft += after.left + (x - before.left) * k - x;
  desk.scrollTop += after.top + (y - before.top) * k - y;
}
function zoomStep(dir) {
  const now = canvas.scale / PX_MM;
  const next = dir > 0 ? ZOOMS.find(z => z > now * 1.01) : [...ZOOMS].reverse().find(z => z < now / 1.01);
  if (next) zoomTo(next * PX_MM);
}
$(".z-in", zoombar).addEventListener("click", () => zoomStep(1));
$(".z-out", zoombar).addEventListener("click", () => zoomStep(-1));
$(".z-fit", zoombar).addEventListener("click", () => {
  canvas.zoomed = false; fitScale(true); drawCanvas(); desk.scrollTo({ left: 0, top: 0 });
});
// Ctrl + scroll, and pinching on a trackpad (which browsers send as Ctrl + scroll), zooms.
$(".stage", cv).addEventListener("wheel", e => {
  if (!e.ctrlKey) return;
  e.preventDefault();
  zoomTo(canvas.scale * Math.exp(-e.deltaY * 0.002), e.clientX, e.clientY);
}, { passive: false });

function drawCanvas() {
  const s = canvas.scale, stage = $(".stage", cv), page = kinds.write.sheet;
  if (!s) return;
  const { w, h } = pageSize(), m = margins(), n = extraPages.length + 1;
  // Zoomed in, the canvas grows past the desk and the desk scrolls; the rulers grow with it.
  const wide = w * s + OFF + 56 + RULER;
  cv.style.width = canvas.zoomed ? `${Math.ceil(wide)}px` : "";
  const level = Math.round((s / PX_MM) * 100);
  $(".z-level", zoombar).value = `${level}%`;
  $(".z-in", zoombar).disabled = s / PX_MM >= ZOOMS.at(-1) - 0.001;
  $(".z-out", zoombar).disabled = s / PX_MM <= ZOOMS[0] + 0.001;
  if (!stage.clientWidth) return;
  const stageH = Math.max(n * h * s + (n - 1) * PAGE_GAP + OFF + 56, 220);
  const bw = Number(wf.elements.box_w.value), bh = Number(wf.elements.box_h.value);
  pageEls().forEach((el, k) => {
    Object.assign(el.style, { left: `${OFF}px`, top: `${OFF + k * (h * s + PAGE_GAP)}px`, width: `${w * s}px`, height: `${h * s}px` });
    const a = $(".area", el);
    Object.assign(a.style, { left: `${(m.l / w) * 100}%`, top: `${(m.t / h) * 100}%`, width: `${(bw / w) * 100}%`, height: `${(bh / h) * 100}%` });
    a.classList.toggle("flush", !(m.t || m.r || m.b || m.l));
  });
  stage.style.height = `${stageH}px`;
  drawRuler($(".ruler.h", cv), stage.clientWidth, w, s, true);
  drawRuler($(".ruler.v", cv), stageH, h, s, false, n);
  $(".dims", page).textContent = `${w} × ${h} mm`;
  const [e, so] = [$(".handle.e", page), $(".handle.s", page)];
  e.setAttribute("aria-valuenow", w); e.setAttribute("aria-valuetext", `${w} millimetres wide`);
  so.setAttribute("aria-valuenow", h); so.setAttribute("aria-valuetext", `${h} millimetres tall`);
  placeTakebar();
}

// A ruler in millimetres, like a word processor's: white where the page is, ticks every mm or so.
// With several pages (`count`), the ruler starts again at 0 beside each one.
function drawRuler(el, lengthPx, activeMm, s, across, count = 1) {
  const step = s >= 4 ? 1 : s >= 2 ? 2 : 5, every = [10, 20, 50, 100].find(n => n * s >= 34) || 100;
  const total = count > 1 ? Math.floor(activeMm) : Math.floor((lengthPx - OFF) / s);
  const a = (activeMm * s).toFixed(1), [W, H] = across ? [lengthPx, RULER] : [RULER, lengthPx];
  let ticks = "", labels = "", bands = "";
  for (let k = 0; k < count; k++) {
    const o = OFF + k * (activeMm * s + PAGE_GAP);
    bands += across ? `<rect class="band" x="${o}" y="0" width="${a}" height="${RULER}"/>`
      : `<rect class="band" x="0" y="${o}" width="${RULER}" height="${a}"/>`;
    for (let mm = 0; mm <= total; mm += step) {
      const p = (o + mm * s).toFixed(1), len = mm % every === 0 ? 9 : mm % 5 === 0 ? 6 : 3;
      ticks += across ? `M${p} ${RULER}v-${len}` : `M${RULER} ${p}h-${len}`;
      if (mm % every === 0) {
        labels += across ? `<text x="${p}" y="9">${mm}</text>` : `<text x="9" y="${p}" transform="rotate(-90 9 ${p})">${mm}</text>`;
      }
    }
  }
  el.innerHTML = `<svg width="${W}" height="${H}" viewBox="0 0 ${W} ${H}">${bands}<path d="${ticks}"/>${labels}</svg>`;
}

function boxChanged() {
  fitScale(); drawCanvas(); markStale();
  wf.dispatchEvent(new Event("change"));  // remembered for next time
  if (state.write) render("write").catch(() => {});
}

for (const [cls, dir] of [["e", "w"], ["s", "h"], ["se", "wh"]]) {
  const handle = $(`.handle.${cls}`, cv), page = kinds.write.sheet;
  handle.addEventListener("pointerdown", e => {
    e.preventDefault();
    handle.setPointerCapture(e.pointerId);
    const start = { x: e.clientX, y: e.clientY, ...pageSize() };
    page.classList.add("dragging");
    const move = ev => {
      if (dir.includes("w")) setPage("w", start.w + (ev.clientX - start.x) / canvas.scale);
      if (dir.includes("h")) setPage("h", start.h + (ev.clientY - start.y) / canvas.scale);
      drawCanvas();
    };
    const end = () => {
      handle.removeEventListener("pointermove", move);
      page.classList.remove("dragging");
      boxChanged();
    };
    handle.addEventListener("pointermove", move);
    handle.addEventListener("pointerup", end, { once: true });
    handle.addEventListener("pointercancel", end, { once: true });
  });
  if (dir.length === 1) {
    handle.addEventListener("keydown", e => {
      const d = { ArrowRight: 1, ArrowUp: 1, ArrowLeft: -1, ArrowDown: -1 }[e.key];
      if (!d) return;
      e.preventDefault();
      setPage(dir, pageSize()[dir] + d * (e.shiftKey ? 10 : 1));
      boxChanged();
    });
  }
}
let resizing;
window.addEventListener("resize", () => { clearTimeout(resizing); resizing = setTimeout(() => { fitScale(true); drawCanvas(); }, 150); });

// On a custom-sized page, offer to make the page exactly as tall as the writing needs.
function syncFit(data) {
  const b = $(".fit", kinds.write.result);
  if (!b) return;
  const m = margins(), have = pageSize().h;
  const want = clampPage(Math.ceil(data.content.h + 2 + m.t + m.b));
  b.hidden = wf.elements.paper.value !== "custom" || data.pages.length > 1 || !data.content.h || Math.abs(want - have) < 3;
  b.textContent = want > have ? `Make the page taller to fit the writing (${want} mm)` : `Trim the page to the writing (${want} mm tall)`;
  b.onclick = () => { setPage("h", want); boxChanged(); };
}

// ---------- the Write tab's lines: pick one, flip between its takes, or write a new take ----------
const lines = { sel: -1, data: null, busy: false };
const bar = $(".takebar", cv), use = $("#use-write");
const pct = (mm, of) => `${(mm / of) * 100}%`;

// The words the checker read differently, e.g. "Marine Prade" for "Marine Parade" -> ["Prade", "Parade"].
function misread(text, got) {
  const a = text.split(/\s+/).filter(Boolean), b = (got || "").split(/\s+/).filter(Boolean);
  let i = 0, j = 0;
  while (i < a.length && i < b.length && a[i] === b[i]) i++;
  while (j < a.length - i && j < b.length - i && a[a.length - 1 - j] === b[b.length - 1 - j]) j++;
  return [b.slice(i, b.length - j).join(" "), a.slice(i, a.length - j).join(" ")];
}
function verdict(l) {
  if (!l.flagged) return "Reads back correctly";
  if (!l.recognized) return "Couldn't be read back at all";
  const [got, want] = misread(l.text, l.recognized);
  if (!got) return `“${want}” seems to be missing`;
  return want ? `Reads as “${got}”, not “${want}”` : `Reads as “${got}”`;
}

// Everything that changes when a piece is shown again: the ink, its lines, the tally, the downloads.
function showPiece(data, afterRetry = false) {
  showSvg("write", data);
  if (lines.sel >= data.lines.length) lines.sel = -1;
  drawLines(data);
  const box = kinds.write.result, n = data.lines.length, bad = data.lines.filter(l => l.flagged).length;
  const pagesNote = data.pages.length > 1 ? ` on ${data.pages.length} pages` : "";
  box.innerHTML = `
    <p class="tally ${bad ? "warn" : "ok"}"></p>
    <div class="actions bulk" hidden></div>
    <p class="warn overflow" hidden>A line runs outside the box. Make the writing area wider or the size smaller. If you make it wider, press <b>Write it</b> again so the text wraps to the new width.</p>
    <p class="fit-row"><button type="button" class="linkish fit" hidden></button></p>
    <p class="hint">Click a line to see its takes. Keys: <kbd>↑</kbd> <kbd>↓</kbd> choose a line, <kbd>←</kbd> <kbd>→</kbd> flip between takes, <kbd>R</kbd> new take, <kbd>E</kbd> edit the line's text (or double-click it). Under a line, click a word to write just that word again.</p>`;
  $(".tally", box).textContent = bad
    ? `${plural(n, "line")}${pagesNote} · ${bad} ${bad === 1 ? "needs" : "need"} a look${afterRetry ? ", even with a new take" : ""}. ${bad === 1 ? "It has" : "They have"} an orange mark.`
    : `${plural(n, "line")}${pagesNote} · ${n === 1 ? "it reads" : "every line reads"} back correctly${afterRetry ? " now" : ""}.`;
  if (bad) {
    const acts = $(".bulk", box);
    acts.hidden = false;
    acts.append(button("ghost", bad === 1 ? "New take of that line" : `New takes of those ${bad} lines`, () => runWrite("write", "retry")));
    acts.insertAdjacentHTML("beforeend", `<span class="hint">The lines that read back correctly are kept.</span>`);
  }
  $(".overflow", box).hidden = !data.overflow;
  syncFit(data);
  use.hidden = false;
  $(".anyway-row", use).hidden = !bad;
  if (!bad) $(".anyway", use).checked = false;
  syncDownloads();
}

// Which page a line is on, and where on it (mm from the writing area's top left).
function lineAt(i) {
  const pages = lines.data?.pages || [];
  const page = pages.findIndex(p => p.line_boxes[i]);
  return page < 0 ? null : { page, box: pages[page].line_boxes[i] };
}

function drawLines(data) {
  lines.data = data;
  const layers = pageEls().map(el => $(".lines", el)), refocus = layers.some(l => l.contains(document.activeElement));
  const { w, h } = data.box;
  layers.forEach((layer, k) => layer.replaceChildren(...data.lines.flatMap((l, i) => {
    const b = data.pages[k].line_boxes[i];
    if (!b) return [];
    const [x0, y0, x1, y1] = b, pad = Math.max(0.6, (y1 - y0) * 0.12);
    const el = button("line", "", () => selectLine(i));
    el.dataset.i = i;
    el.classList.toggle("flagged", l.flagged);
    el.classList.toggle("writing", lines.busy && i === lines.sel);
    Object.assign(el.style, { top: pct(y0 - pad, h), height: pct(y1 - y0 + 2 * pad, h) });
    el.setAttribute("aria-label", `Line ${i + 1}: ${l.text}. ${verdict(l)}. Take ${l.take + 1} of ${l.takes.length}.`);
    if (l.flagged) {
      const squiggle = Object.assign(document.createElement("span"), { className: "squiggle" });
      Object.assign(squiggle.style, { left: pct(x0, w), width: pct(x1 - x0, w) });
      el.append(squiggle);
    }
    return [el];
  })));
  selectLine(lines.sel, refocus);
}

function selectLine(i, focus = false) {
  const n = lines.data ? lines.data.lines.length : 0, was = lines.sel;
  lines.sel = i < 0 || !n ? -1 : Math.min(n - 1, i);
  if (lines.sel !== was) $(".tb-text", bar).hidden = true;  // an edit belongs to its line
  for (const el of $$(".line", cv)) {
    const on = Number(el.dataset.i) === lines.sel;
    el.classList.toggle("sel", on);
    el.setAttribute("aria-pressed", String(on));
    if (on && focus) el.focus();
  }
  placeTakebar();
}

// The takes bar sits just under the chosen line, or just over it if there's no room below.
function placeTakebar() {
  const d = lines.data, l = d?.lines[lines.sel], at = l && lineAt(lines.sel), page = at && pageEls()[at.page];
  bar.hidden = !l || !at || !page || page.classList.contains("busy");
  if (bar.hidden) return;
  const b = at.box;
  $(".tb-count", bar).textContent = `Take ${l.take + 1} of ${l.takes.length}`;
  const v = $(".tb-verdict", bar);
  v.textContent = lines.busy ? "Writing a new take…" : verdict(l);
  v.className = `tb-verdict ${lines.busy ? "" : l.flagged ? "bad" : "ok"}`;
  $(".tb-prev", bar).disabled = $(".tb-next", bar).disabled = lines.busy || l.takes.length < 2;
  $(".tb-new", bar).disabled = $(".tb-edit", bar).disabled = lines.busy;
  // Each word, to write just that one again; the ones the checker read wrongly are marked.
  const words = l.text.split(/\s+/).filter(Boolean), wrong = new Set(misread(l.text, l.recognized)[1].split(" "));
  const row = $(".tb-words", bar);
  row.hidden = words.length < 2 || !$(".tb-text", bar).hidden;
  row.replaceChildren(row.firstElementChild, ...words.map((w, k) => {
    const b = button(l.flagged && wrong.has(w) ? "misread" : "", w, () => rewrite(`words/${k}/new-take`, null, `Writing “${w}” again…`));
    b.disabled = lines.busy;
    b.title = `Write “${w}” again, keeping the rest of the line`;
    return b;
  }));
  const area = $(".area", page), stage = bar.parentElement, perMm = area.offsetHeight / d.box.h;
  const left = page.offsetLeft + area.offsetLeft, top = page.offsetTop + area.offsetTop;
  bar.style.left = `${left}px`;
  bar.style.maxWidth = `${Math.max(240, stage.clientWidth - left - 8)}px`;
  const below = top + b[3] * perMm + 10, above = top + b[1] * perMm - bar.offsetHeight - 10;
  bar.style.top = `${below + bar.offsetHeight <= stage.offsetHeight || above < 0 ? below : above}px`;
}

async function flipTake(step) {
  const l = lines.data?.lines[lines.sel];
  if (!l || lines.busy || l.takes.length < 2) return;
  const take = (l.take + step + l.takes.length) % l.takes.length;
  try {
    const res = await postJSON(`/api/jobs/${state.write.job}/lines/${lines.sel}/pick`, { take, settings: settingsFrom(wf) });
    showPiece(await res.json());
  } catch (e) { $(".tb-verdict", bar).textContent = e.message; }
}

// Write part of the chosen line again, or the line with new text, then show the piece again.
async function rewrite(path, body, message) {
  const i = lines.sel;
  if (i < 0 || lines.busy || !state.write) return;
  lines.busy = true;
  drawLines(lines.data);
  $(".tb-verdict", bar).textContent = message;
  try {
    const opts = body ? { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) } : { method: "POST" };
    const job = await (await api(`/api/jobs/${state.write.job}/lines/${i}/${path}`, opts)).json();
    await poll(job.id, j => { if (j.status === "queued") $(".tb-verdict", bar).textContent = "Waiting for the writer to finish another job…"; });
    lines.busy = false;
    await render("write");
  } catch (e) {
    lines.busy = false;
    drawLines(lines.data);
    $(".tb-verdict", bar).textContent = e.message;
  }
}

// Change the chosen line's text: just that line is written again.
// (Not a <form>: the takes bar sits inside the Write form, and forms can't nest.)
const textForm = $(".tb-text", bar), textInput = $(".tb-input", bar);
function editLine() {
  const l = lines.data?.lines[lines.sel];
  if (!l || lines.busy) return;
  textForm.hidden = false;
  textInput.value = l.text;
  placeTakebar();
  textInput.focus();
  textInput.select();
}
function closeEdit() { textForm.hidden = true; placeTakebar(); }
function writeEdit() {
  const l = lines.data?.lines[lines.sel], text = textInput.value.trim();
  textForm.hidden = true;
  if (!l || !text || text === l.text) { placeTakebar(); return; }
  rewrite("text", { text }, "Writing the line again…");
}
$(".tb-write", bar).addEventListener("click", writeEdit);
$(".tb-cancel", bar).addEventListener("click", closeEdit);
textInput.addEventListener("keydown", e => {
  if (e.key === "Enter") { e.preventDefault(); writeEdit(); }  // not the Write form's own submit
  else if (e.key === "Escape") { e.stopPropagation(); closeEdit(); }
});
$(".tb-edit", bar).addEventListener("click", editLine);
cv.addEventListener("dblclick", e => { const el = e.target.closest(".line"); if (el) { selectLine(Number(el.dataset.i)); editLine(); } });

async function newTake() {
  const i = lines.sel;
  if (i < 0 || lines.busy || !state.write) return;
  lines.busy = true;
  drawLines(lines.data);
  try {
    const job = await (await api(`/api/jobs/${state.write.job}/lines/${i}/new-take`, { method: "POST" })).json();
    await poll(job.id, j => { if (j.status === "queued") $(".tb-verdict", bar).textContent = "Waiting for the writer to finish another job…"; });
    lines.busy = false;
    await render("write");
  } catch (e) {
    lines.busy = false;
    drawLines(lines.data);
    $(".tb-verdict", bar).textContent = e.message;
  }
}

cv.addEventListener("click", e => { if (e.target.matches(".lines")) selectLine(-1); });
$(".tb-prev", bar).addEventListener("click", () => flipTake(-1));
$(".tb-next", bar).addEventListener("click", () => flipTake(1));
$(".tb-new", bar).addEventListener("click", newTake);
cv.addEventListener("keydown", e => {
  if (!lines.data || e.target.closest(".handle, .tb-text") || e.ctrlKey || e.metaKey || e.altKey) return;
  const k = e.key, chosen = lines.sel >= 0;
  if (k === "ArrowDown" || k === "ArrowUp") selectLine(chosen ? lines.sel + (k === "ArrowDown" ? 1 : -1) : 0, true);
  else if (chosen && (k === "ArrowLeft" || k === "ArrowRight")) flipTake(k === "ArrowRight" ? 1 : -1);
  else if (chosen && (k === "r" || k === "R")) newTake();
  else if (chosen && (k === "e" || k === "E")) editLine();
  else if (chosen && k === "Escape") selectLine(-1);
  else return;
  e.preventDefault();
});

function syncDownloads() {
  const blocked = !$(".anyway-row", use).hidden && !$(".anyway", use).checked;
  $$("button[data-fmt]", use).forEach(b => { b.disabled = blocked; });
}
$(".anyway", use).addEventListener("change", syncDownloads);
$$("button[data-fmt]", use).forEach(b => b.addEventListener("click", async () => {
  try {
    const res = await postJSON(`/api/jobs/${state.write.job}/export`, { fmt: b.dataset.fmt, settings: settingsFrom(wf), allow_flagged: $(".anyway", use).checked });
    const several = res.headers.get("content-type") === "application/zip";  // a page each, when the writing runs over
    saveBlob(await res.blob(), several ? `handwriting-${b.dataset.fmt}.zip` : `handwriting.${b.dataset.fmt}`);
    say(use, "");
  } catch (e) { say(use, e.message, true); }
}));

// ---------- the Envelope tab shows where and how the address will go before anything is written ----------
function formatAddress() {
  const el = ef.elements, clean = s => s.trim().replace(/[,.]+$/, "").trim();
  const pc = el.postcode.value.replace(/\s+/g, "").toUpperCase();
  return [el.name.value, el.a1.value, el.a2.value].map(clean).filter(Boolean)
    .concat([clean(el.town.value).toUpperCase(), pc.length > 3 ? `${pc.slice(0, -3)} ${pc.slice(-3)}` : pc].filter(Boolean));
}
function drawGuide() {
  if (state.env || !state.envelopes) return;  // once written, the handwriting stays until rewritten
  const g = state.envelopes[ef.elements.envelope.value], sheet = kinds.env.sheet, addr = $(".addr", sheet);
  sheet.style.aspectRatio = `${g.w} / ${g.h}`;
  Object.assign(addr.style, {
    left: `${(g.x / g.w) * 100}%`, top: `${(g.y / g.h) * 100}%`, width: `${(g.bw / g.w) * 100}%`, height: `${(g.bh / g.h) * 100}%`,
    fontSize: `${(Number(ef.elements.size_pt.value) * 0.3528 / g.w) * 100}cqw`,
  });
  addr.replaceChildren(...formatAddress().map(line => Object.assign(document.createElement("div"), { textContent: line })));
}
ef.addEventListener("input", drawGuide);

// ---------- mail merge ----------
const mf = $("#merge-form");
const merge = { check: null, mapping: null, speed: null, test: null, running: false };
$(".look", mf).innerHTML = lookTools({ size: 16, spacingClass: "note-only", align: false, paragraphs: true });
remember(mf, "merge");
bindLook(mf);

function syncMode() {
  const letter = mf.elements.mode.value === "letter";
  $$(".note-only", mf).forEach(el => { el.hidden = !letter; });
  $("#mapping").hidden = letter || !merge.check;
  $("#column-chips").hidden = !letter || !merge.check;
}

function mergeData(extra = {}) {
  const fd = new FormData(), letter = mf.elements.mode.value === "letter";
  fd.set("profile", profile());
  fd.set("mode", mf.elements.mode.value);
  fd.set("template", mf.elements.template.value);
  fd.set("columns", !letter && merge.mapping ? JSON.stringify(merge.mapping) : "");
  fd.set("settings", JSON.stringify(settingsFrom(mf)));
  fd.set("recipients", mf.elements.recipients.files[0]);
  for (const [k, v] of Object.entries(extra)) fd.set(k, v);
  return fd;
}

let checkTimer;
const NO_CHECK = $("#merge-check").innerHTML;
function checkSoon(ms = 300, fresh = false) {
  clearTimeout(checkTimer);
  checkTimer = setTimeout(() => runCheck(fresh), ms);
}
async function runCheck(fresh) {
  const out = $("#merge-check");
  if (!mf.elements.recipients.files[0]) {
    merge.check = null; out.innerHTML = NO_CHECK; syncMode(); syncRun(); return;
  }
  if (fresh) merge.mapping = null;
  try {
    merge.check = await (await api("/api/merge/preview", { method: "POST", body: mergeData() })).json();
  } catch (e) {
    merge.check = null; out.innerHTML = `<p class="warn"></p>`; $(".warn", out).textContent = e.message;
    syncMode(); syncRun(); return;
  }
  if (!merge.mapping) merge.mapping = merge.check.mapping;
  if (fresh) { renderMapping(); renderChips(); }
  renderCheck(); syncMode(); syncRun();
}

// [role, label, most columns it can combine, hint]
const ROLES = [
  ["name", "Name", 3, "Put together with spaces, for example title, first name and surname."],
  ["address", "Address lines", 6, "One line each, in this order."],
  ["town", "Post town", 1], ["postcode", "Postcode", 1],
];
function renderMapping() {
  const box = $("#mapping");
  box.innerHTML = `<h3>Which column is which?</h3><p class="hint">Filled in from the column names. Change any that are wrong.</p>`;
  for (const role of ROLES) {
    const fs = Object.assign(document.createElement("fieldset"), { className: "map-row" });
    box.append(fs);
    mappingRow(fs, role);
  }
}
function mappingRow(fs, [role, label, most, hint]) {
  const chosen = [merge.mapping[role]].flat().filter(Boolean);
  fs.innerHTML = `<legend>${label}</legend><div class="selects"></div>${hint ? `<p class="hint">${hint}</p>` : ""}`;
  // one spare empty choice under multi-column fields, so another column can be added
  for (let i = 0; i < Math.max(1, Math.min(most, chosen.length + (most > 1 ? 1 : 0))); i++) {
    const sel = document.createElement("select");
    sel.setAttribute("aria-label", most > 1 ? `${label}, column ${i + 1}` : label);
    sel.append(new Option(i < chosen.length || most === 1 ? "(none)" : "(add another column)", ""),
      ...merge.check.columns.map(c => new Option(c, c)));
    sel.value = chosen[i] || "";
    sel.addEventListener("change", () => {
      const vals = $$("select", fs).map(s => s.value).filter(Boolean);
      merge.mapping[role] = most > 1 ? vals : vals[0] || null;
      if (most > 1) { mappingRow(fs, [role, label, most, hint]); $$("select", fs)[Math.min(i, vals.length)]?.focus(); }
      checkSoon(0);
    });
    $(".selects", fs).append(sel);
  }
}

function renderChips() {
  const box = $("#column-chips"), ta = mf.elements.template;
  box.innerHTML = `<span class="hint">Insert a column:</span>`;
  for (const c of merge.check.columns) {
    box.append(button("chip", c, () => {
      const tag = `{{${c}}}`, at = ta.selectionStart ?? ta.value.length;
      ta.setRangeText(tag, at, ta.selectionEnd ?? at, "end");
      ta.focus(); ta.dispatchEvent(new Event("input", { bubbles: true }));
    }));
  }
}

function renderCheck() {
  const c = merge.check, out = $("#merge-check"), letter = mf.elements.mode.value === "letter";
  out.innerHTML = `<h2></h2><p class="summary"></p><ul class="problems errors"></ul><ul class="problems warnings"></ul>
    <h3 class="samples-head">The first pieces, as they'll be written</h3><div class="samples"></div>
    <p class="hint">Rows count from the first recipient, so the header row isn't counted.</p>`;
  $("h2", out).textContent = `${plural(c.rows, "recipient")} in the spreadsheet`;
  const lines = Number.isInteger(c.lines_per_piece) ? c.lines_per_piece : c.lines_per_piece.toFixed(1);
  $(".summary", out).textContent = c.errors.length ? "Fix the problems below before producing the mailing."
    : merge.speed ? `The trial took ${duration(merge.speed)} a piece, so all ${c.rows} should take about ${duration(merge.speed * c.rows)}.`
    : `Writing them all should take ${between(c.estimate_s)} on this computer (about ${lines} lines a piece). A trial of the first 3 gives a better estimate.`;
  for (const [cls, items] of [["errors", c.errors], ["warnings", c.warnings]]) {
    for (const text of items) $(`.${cls}`, out).append(Object.assign(document.createElement("li"), { textContent: text }));
  }
  $(".samples-head", out).hidden = !c.samples.length;
  for (const s of c.samples) {
    const fig = Object.assign(document.createElement("figure"), { className: `piece ${letter ? "note" : "env"}` });
    fig.innerHTML = `<figcaption></figcaption><div class="text"></div>`;
    $("figcaption", fig).textContent = `Row ${s.row}`;
    $(".text", fig).textContent = s.text;
    $(".samples", out).append(fig);
  }
}

function syncRun() {
  const c = merge.check, ok = !!c && !c.errors.length && !!profile() && !merge.running;
  $("#merge-run").disabled = $("#merge-test").disabled = !ok;
  $("#merge-test").hidden = !!c && c.rows <= 3;
  $("#merge-run").textContent = c && !c.errors.length ? `Produce all ${c.rows}` : "Produce the mailing";
}

mf.elements.mode.addEventListener("change", () => { syncMode(); checkSoon(0, true); });
mf.elements.recipients.addEventListener("change", () => { merge.speed = null; checkSoon(0, true); });
dropZone(mf.elements.recipients.closest("label"), mf.elements.recipients);
dropZone($("#merge-check"), mf.elements.recipients);  // the big empty panel asks for the spreadsheet
mf.elements.template.addEventListener("input", () => checkSoon());
$$("input[name=box_w], input[name=size_pt]", mf).forEach(el => el.addEventListener("change", () => checkSoon()));
syncMode();

const tidyTrial = () => { if (merge.test) api(`/api/jobs/${merge.test}`, { method: "DELETE" }).catch(() => {}); merge.test = null; };
$("#merge-test").addEventListener("click", () => startMerge(3));
mf.addEventListener("submit", e => { e.preventDefault(); startMerge(0); });

async function startMerge(limit) {
  tidyTrial();
  const fd = mergeData({ allow_flagged: mf.elements.allow_flagged.checked ? "true" : "false", limit: String(limit) });
  try {
    const job = await (await api("/api/merge", { method: "POST", body: fd })).json();
    if (!limit) store.set("mergeJob", job.id);
    await watchMerge(job.id, limit);
  } catch (e) {
    const out = $("#merge-status");
    out.hidden = false; out.innerHTML = `<p class="warn"></p>`; $(".warn", out).textContent = e.message;
  }
}

async function watchMerge(id, limit) {
  const out = $("#merge-status");
  merge.running = true; syncRun();
  out.hidden = false;
  out.innerHTML = `<h2>${limit ? `Trying the first ${limit}` : "Producing the mailing"}</h2>
    <p class="status" role="status">Starting…</p><div class="bar"><i></i></div>
    <div class="actions"><button type="button" class="ghost stop">Stop</button></div>
    <p class="hint">${limit ? "" : "You can leave this page open or come back to it later: the work carries on."}</p>`;
  const stop = $(".stop", out);
  stop.hidden = !!limit;
  stop.addEventListener("click", async () => {
    stop.disabled = true; stop.textContent = "Stopping…";
    try { await api(`/api/jobs/${id}/cancel`, { method: "POST" }); } catch {}
  });
  try {
    const done = await poll(id, j => {
      const left = j.progress > 0.02 && j.status === "running" ? (j.elapsed / j.progress) * (1 - j.progress) : 0;
      $(".status", out).textContent = (j.status === "queued" ? "Waiting for the writer to finish another job" : j.message || "Working")
        + (left && !j.cancelled ? `. About ${duration(left)} left.` : ".");
      $(".bar i", out).style.width = `${Math.round(j.progress * 100)}%`;
    });
    if (done.status === "cancelled") { out.innerHTML = `<p class="empty">Stopped before anything was written.</p>`; store.drop("mergeJob"); }
    else if (limit) showTrial(id, done.result);
    else showMailing(id, done.result);
  } catch (e) {
    out.innerHTML = `<p class="warn"></p>`; $(".warn", out).textContent = e.message;
    if (!limit) store.drop("mergeJob");
  } finally { merge.running = false; syncRun(); }
}

function flaggedNote(r) {
  if (!r.flagged_rows.length) return "";
  const rows = r.flagged_rows.map(f => f.row).join(", "), included = r.pages === r.written;
  return `${plural(r.flagged_rows.length, "piece")} had a line that failed the spelling check and ${included ? "are included" : "were left out"} (rows ${rows}).`;
}

function showTrial(id, r) {
  merge.test = id;
  merge.speed = r.seconds_per_piece;
  const out = $("#merge-status");
  out.innerHTML = `<h2>Trial: the first ${plural(r.rows, "piece")}</h2><p></p><p class="warn"></p><div class="trial"></div>
    <p class="hint">Happy with these? Press <b>Produce all</b> to write the whole mailing.
      <a href="/api/jobs/${id}/mailing.pdf">Download the trial PDF</a> to check how it prints.</p>`;
  $("p", out).textContent = `Took ${duration(r.seconds_per_piece)} a piece.`;
  $(".warn", out).textContent = flaggedNote(r);
  for (const pv of r.previews) {
    const fig = Object.assign(document.createElement("figure"), { className: "trial-piece" });
    fig.innerHTML = `<figcaption>Row ${pv.row}</figcaption>`;
    const paper = document.createElement("div");
    if (pv.page.envelope) {
      paper.className = "envelope";
      paper.innerHTML = `<span class="stamp" aria-hidden="true"></span><div class="addr"></div>`;
      placeOnEnvelope(paper, pv);
    } else {
      paper.className = "sheet";
      paper.style.aspectRatio = `${pv.box.w} / ${pv.box.h}`;
      paper.innerHTML = pv.svg;
    }
    fig.append(paper);
    $(".trial", out).append(fig);
  }
  if (merge.check) renderCheck();
}

function showMailing(id, r) {
  const out = $("#merge-status");
  out.hidden = false;
  out.innerHTML = `<h2>${r.stopped ? "Mailing stopped" : "Mailing ready"}</h2><p class="done"></p><p class="warn"></p>
    <div class="downloads">
      <a class="ghost button" href="/api/jobs/${id}/mailing.pdf">Download the mailing PDF</a>
      <a class="ghost button" href="/api/jobs/${id}/manifest.csv">Download the manifest (CSV)</a>
    </div>
    <p class="hint">The manifest lists every row with its page in the PDF, or why it was left out.</p>
    <button type="button" class="linkish delete">Delete these files from this computer</button>`;
  $(".done", out).textContent = `${r.pages} of ${plural(r.rows, "piece")} are in the PDF, in the spreadsheet's order.`
    + (r.stopped ? ` It was stopped after ${r.written}; the manifest marks the rest as not written.` : "");
  $(".warn", out).textContent = flaggedNote(r);
  $(".delete", out).addEventListener("click", async () => {
    try { await api(`/api/jobs/${id}`, { method: "DELETE" }); } catch {}
    store.drop("mergeJob");
    out.innerHTML = `<p class="empty">Deleted the mailing files from this computer.</p>`;
  });
}

// Pick up a mailing that was running (or finished) when the page was last open.
async function resumeMerge() {
  const id = store.get("mergeJob", null);
  if (!id) return;
  try {
    const j = await (await api(`/api/jobs/${id}`)).json();
    if (j.status === "running" || j.status === "queued") watchMerge(id, 0);
    else if (j.status === "done") showMailing(id, j.result);
    else store.drop("mergeJob");
  } catch { store.drop("mergeJob"); }
}

// ---------- saved notes: open one again, with its takes and picks, after the page was reloaded ----------
const savedBox = $(".saved", wf);
async function savedPieces() { return (await api("/api/pieces")).json(); }

async function openPiece(p) {
  const font = state.profiles.find(f => f.slug === p.profile && f.ready);
  if (font) { $("#profile").value = font.slug; store.set("profile", font.slug); renderFonts(); }
  wf.elements.text.value = p.text;
  state.write = { job: p.id, sig: kinds.write.sig() };
  store.set("piece.write", p.id);
  lines.sel = -1;
  await render("write");
  $(".again", wf).hidden = false;
  markStale();
}

async function listSaved() {
  const ul = $(".saved-list", savedBox);
  ul.innerHTML = `<li class="hint">Looking…</li>`;
  try {
    const all = await savedPieces();
    ul.replaceChildren(...all.map(p => {
      const li = document.createElement("li"), font = state.profiles.find(f => f.slug === p.profile);
      const b = button("", "", async () => {
        try { await openPiece(p); savedBox.open = false; } catch (e) { say(kinds.write.result, e.message, true); }
      });
      b.innerHTML = `<span class="first"></span><span class="about"></span>`;
      $(".first", b).textContent = p.text.split("\n").find(t => t.trim()) || "(empty)";
      $(".about", b).textContent = `${p.saved} · ${font ? font.name : p.profile} · ${plural(p.lines, "line")}`
        + (p.flagged ? ` · ${p.flagged} to check` : "") + (state.write?.job === p.id ? " · open now" : "");
      li.append(b);
      return li;
    }));
    if (!all.length) ul.innerHTML = `<li class="hint">Nothing written yet.</li>`;
  } catch (e) { ul.innerHTML = ""; say(kinds.write.result, e.message, true); }
}
savedBox.addEventListener("toggle", () => { if (savedBox.open) listSaved(); });

// After a reload, open the note that was open before.
async function reopenLast() {
  const id = store.get("piece.write", null);
  if (!id || state.write) return;
  try {
    const p = (await savedPieces()).find(x => x.id === id);
    if (p) await openPiece(p);
  } catch {}
}

// ---------- refine a scanned line without creating a profile ----------
const rf = $("#refine-form");
$(".look", rf).innerHTML = lookTools({ size: 16, spacing: false, align: false });
for (const field of ["size_pt", "natural"]) rf.elements[field].closest(".tool").remove();
rf.elements.texture.value = 0;
rf.elements.pen.value = .3;
remember(rf, "refine");
bindLook(rf);
const beforeLine = $(".scan-before", rf), afterLine = $(".scan-after", rf);
const saveLine = $(".save-line", rf), varyLine = $(".vary-line", rf);
let proofVersion = 0, proofTimer, proofSVG;
function previewLine() {
  const version = ++proofVersion, file = rf.elements.image.files[0];
  clearTimeout(proofTimer);
  saveLine.disabled = true;
  varyLine.disabled = !file || !Number(rf.elements.variation.value);
  afterLine.replaceChildren();
  say(rf, file ? "Tracing the line…" : "");
  if (!file) return;
  proofTimer = setTimeout(async () => {
    const body = new FormData();
    body.set("image", file);
    body.set("settings", JSON.stringify(settingsFrom(rf)));
    try {
      const svg = await (await api("/api/refine", { method: "POST", body })).text();
      if (version !== proofVersion) return;
      proofSVG = svg;
      afterLine.innerHTML = svg;
      saveLine.disabled = false;
      say(rf, "");
    } catch (e) { if (version === proofVersion) say(rf, e.message, true); }
  }, 160);
}
rf.elements.image.addEventListener("change", () => {
  const file = rf.elements.image.files[0];
  if (beforeLine.src) URL.revokeObjectURL(beforeLine.src);
  beforeLine.hidden = !file;
  $(".empty-line", rf).hidden = !!file;
  if (file) beforeLine.src = URL.createObjectURL(file);
  rf.elements.seed.value = 0;
  previewLine();
});
$(".look", rf).addEventListener("input", previewLine);
varyLine.addEventListener("click", () => { rf.elements.seed.value = Number(rf.elements.seed.value) + 1; previewLine(); });
saveLine.addEventListener("click", () => saveBlob(new Blob([proofSVG], { type: "image/svg+xml" }), "refined-line.svg"));

// ---------- start ----------
syncSource();
(async () => {
  try {
    state.envelopes = await (await api("/api/envelopes")).json();
    drawGuide();
    await loadProfiles();
  } catch (e) { $("#font-list").textContent = e.message; }
  const asked = location.hash.slice(1);
  showTab($(`.tab[data-tab="${asked}"]`) ? asked : ready().length ? "write" : "fonts");
  resumeMerge();
  reopenLast();
})();
