const $ = (sel) => document.querySelector(sel);
const SVG_NS = "http://www.w3.org/2000/svg";

const SHORT_LABEL = { ai: "yapay zekâ", mixed: "belirsiz", human: "insan", short: "kısa" };
const LABEL = { ai: "Yapay zekâya benziyor", mixed: "Belirsiz", human: "İnsana benziyor", short: "Değerlendirmek için kısa" };
const SOURCE_NAME = {
  wiki: "Vikipedi", haber: "Vikihaber", web: "Web (mC4)", insan: "Kendi yazın",
  gemini: "Gemini", chatgpt: "ChatGPT", claude: "Claude", diger: "Diğer AI",
};
// "Devam" mesajları: her kopyalamada farklı bir üslup istenir ki örnekler tek bir prompta benzemesin
const MORE_MESSAGES = [
  "Devam et: aynı kurallarla 10 metin daha yaz. Daha önce kullanmadığın tür ve konuları seç.",
  "Devam et: aynı ayraç kurallarıyla 10 metin daha yaz. Bu sefer hepsini bir lise öğrencisi yazmış gibi yaz: ödev, kompozisyon, deneme, kitap özeti.",
  "Devam et: aynı ayraç kurallarıyla 10 metin daha yaz. Bu sefer kısa ve samimi olsun (100-180 kelime): forum mesajı, sosyal medya paylaşımı, arkadaşa e-posta, ürün yorumu.",
  "Devam et: aynı ayraç kurallarıyla 10 metin daha yaz. Bu sefer resmî ve akademik olsun: rapor özeti, makale girişi, dilekçe, resmî yazı, tez paragrafı.",
  "Devam et: aynı ayraç kurallarıyla 10 metin daha yaz. Bu sefer günlük konuşma diline yakın, birinci tekil şahısla yaz: anı, blog, kişisel deneyim, şikâyet yazısı.",
  "Devam et: aynı ayraç kurallarıyla 10 metin daha yaz. Bu sefer haber ve ansiklopedi ağırlıklı olsun; rakam, tarih ve özel isim kullan.",
];

const state = { ready: false, mode: "text", file: null, busy: false, training: false, source: "gemini", lastResult: null, meta: null, moreIdx: 0 };

/* ================================================================ yardımcılar */
const fmt = (n, d = 3) => (n == null || Number.isNaN(n) ? "—" : n.toFixed(d).replace(".", ","));
const pct = (x) => `%${Math.round(x * 100)}`;
const s100 = (p) => (p == null ? "—" : String(Math.round(p * 100)));
const dotClass = (label) => `dot dot-${label === "short" ? "mixed" : label}`;
// Genel etiketi kaba sınıfa indir (iki görüşü karşılaştırmak için)
const coarse = (l) => ({ ai: "ai", partial: "ai", mixed: "mixed", suspect: "mixed", human: "human" }[l] || "mixed");

function el(tag, attrs = {}, ...children) {
  const node = tag.startsWith("svg:") ? document.createElementNS(SVG_NS, tag.slice(4)) : document.createElement(tag);
  for (const [k, v] of Object.entries(attrs)) {
    if (v == null) continue;
    if (k === "class") node.setAttribute("class", v);
    else if (k === "text") node.textContent = v;
    else node.setAttribute(k, v);
  }
  for (const c of children) if (c != null) node.append(c);
  return node;
}

async function api(path, options = {}) {
  const res = await fetch(path, options);
  const data = await res.json().catch(() => ({}));
  if (!res.ok) throw new Error(data.detail || `Sunucu hatası (${res.status})`);
  return data;
}

/* ================================================================ yönlendirme */
function route() {
  const view = location.hash === "#/veri" ? "data" : "analyze";
  $("#view-analyze").hidden = view !== "analyze";
  $("#view-data").hidden = view !== "data";
  document.querySelectorAll(".nav a").forEach((a) => {
    if (a.dataset.view === view) a.setAttribute("aria-current", "page");
    else a.removeAttribute("aria-current");
  });
  if (view === "data") loadData();
}
window.addEventListener("hashchange", route);

/* ================================================================ durum */
const LM_STATUS = { off: "kapalı", loading: "yükleniyor", ready: "hazır", error: "yüklenemedi" };

async function pollStatus() {
  let again = true;
  try {
    const s = await api("/api/status");
    state.ready = s.classifier === "ready";
    state.training = s.training;
    const m = s.classifier_meta;
    $("#models").textContent = [
      m ? `Sınıflandırıcı: ${m.trained_at} tarihinde ${m.n_human} insan + ${m.n_ai} AI örneğiyle eğitildi, AUROC ${fmt(m.auroc)}` : "Sınıflandırıcı: eğitiliyor",
      `İkinci görüş: ${s.lm_model.split("/").pop()} (${s.lm_method}), ${LM_STATUS[s.lm]}`,
    ].join(" · ");
    if (!state.ready) setStatus("loading", "İlk eğitim sürüyor…");
    else if (s.lm === "loading") setStatus("ready", "Hazır · ikinci görüş yükleniyor");
    else if (s.lm === "error") setStatus("ready", "Hazır · ikinci görüş yok");
    else { setStatus("ready", s.lm === "ready" ? "Hazır · iki görüş" : "Hazır"); again = s.training; }
    updateButtons();
  } catch {
    setStatus("error", "Sunucuya ulaşılamıyor");
  }
  if (again) setTimeout(pollStatus, 3000);
}
function setStatus(st, text) {
  $("#status").dataset.state = st;
  $("#status").textContent = text;
}

/* ================================================================ İNCELE: giriş */
const tabText = $("#tab-text"), tabFile = $("#tab-file");
function selectTab(mode) {
  state.mode = mode;
  const isText = mode === "text";
  tabText.setAttribute("aria-selected", isText);
  tabFile.setAttribute("aria-selected", !isText);
  tabText.tabIndex = isText ? 0 : -1;
  tabFile.tabIndex = isText ? -1 : 0;
  $("#panel-text").hidden = !isText;
  $("#panel-file").hidden = isText;
  $("#wordcount").style.visibility = isText ? "visible" : "hidden";
  $("#error").hidden = true;
  updateButtons();
}
tabText.addEventListener("click", () => selectTab("text"));
tabFile.addEventListener("click", () => selectTab("file"));
tabText.parentElement.addEventListener("keydown", (e) => {
  if (e.key !== "ArrowLeft" && e.key !== "ArrowRight") return;
  const next = state.mode === "text" ? "file" : "text";
  selectTab(next);
  (next === "text" ? tabText : tabFile).focus();
});

const countWords = (t) => (t.trim().match(/\S+/g) || []).length;
$("#text").addEventListener("input", () => {
  $("#wordcount").textContent = `${countWords($("#text").value)} kelime · en az 80 kelime önerilir`;
  updateButtons();
});
$("#text").addEventListener("keydown", (e) => {
  if ((e.ctrlKey || e.metaKey) && e.key === "Enter" && !$("#analyze").disabled) analyze();
});

function setFile(file) {
  state.file = file || null;
  $("#drop-title").textContent = file ? file.name : "Dosyayı sürükleyip bırak";
  $("#drop-sub").textContent = file
    ? `${Math.max(1, Math.round(file.size / 1024))} KB · değiştirmek için tıkla ya da başka dosya bırak`
    : "ya da seçmek için tıkla · PDF, DOCX, TXT · en fazla 20 MB";
  $("#error").hidden = true;
  updateButtons();
}
const drop = $("#drop");
$("#file").addEventListener("change", (e) => setFile(e.target.files[0]));
["dragenter", "dragover"].forEach((ev) => drop.addEventListener(ev, (e) => { e.preventDefault(); drop.classList.add("is-over"); }));
["dragleave", "drop"].forEach((ev) => drop.addEventListener(ev, () => drop.classList.remove("is-over")));
drop.addEventListener("drop", (e) => { e.preventDefault(); if (e.dataTransfer.files.length) setFile(e.dataTransfer.files[0]); });

function updateButtons() {
  const hasInput = state.mode === "text" ? $("#text").value.trim().length > 0 : !!state.file;
  const btn = $("#analyze");
  btn.disabled = !state.ready || !hasInput || state.busy;
  if (!state.busy) btn.textContent = state.ready ? "İncele" : "Model hazırlanıyor…";
  $("#save-sample").disabled = !$("#sample-text").value.trim();
  $("#calibrate").disabled = state.training;
}

$("#analyze").addEventListener("click", analyze);
async function analyze() {
  const btn = $("#analyze");
  $("#error").hidden = true;
  state.busy = true;
  btn.classList.add("is-busy");
  btn.textContent = "İnceleniyor…";
  updateButtons();
  try {
    let data;
    if (state.mode === "text") {
      data = await api("/api/analyze", {
        method: "POST", headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ text: $("#text").value }),
      });
    } else {
      const fd = new FormData();
      fd.append("file", state.file);
      data = await api("/api/analyze-file", { method: "POST", body: fd });
    }
    renderResult(data);
  } catch (err) {
    $("#error").textContent = err.message;
    $("#error").hidden = false;
  } finally {
    state.busy = false;
    btn.classList.remove("is-busy");
    updateButtons();
  }
}

/* ================================================================ İNCELE: sonuç */
function renderResult(d) {
  state.lastResult = d;
  const o = d.overall;
  $("#r-source").textContent = d.source;
  $("#r-label").textContent = o.label_text;
  $("#r-swatch").dataset.label = o.label;
  $("#r-warning").hidden = o.reliable;
  $("#r-score").textContent = s100(o.score);
  $("#r-share").textContent = pct(o.suspect_share);
  $("#r-segments").textContent = d.segments.length;
  $("#r-words").textContent = o.words.toLocaleString("tr-TR");

  // İkinci görüş
  const so = d.second_opinion, second = $("#r-second");
  if (so.available) {
    const agree = coarse(o.label) === coarse(so.label);
    second.dataset.agree = agree;
    second.replaceChildren(
      el("span", { class: "second-name", text: `İkinci görüş (${so.model})` }),
      el("span", { class: "second-label" }, el("i", { class: dotClass(so.label) }), so.label_text),
      el("span", { class: "second-note", text: agree ? "iki görüş aynı yönde" : "iki görüş ayrışıyor, sonucu temkinli oku" }),
    );
  } else {
    second.dataset.agree = "";
    second.replaceChildren(el("span", { class: "second-note", text: so.reason || "İkinci görüş kapalı ya da yükleniyor." }));
  }

  // Belge
  const doc = $("#r-doc");
  doc.replaceChildren();
  d.segments.forEach((seg, i) => {
    const text = el("div", { class: "seg-text" }, ...seg.text.split("\n").map((p) => el("p", { text: p })));
    const meta = el("div", { class: "seg-meta" },
      el("b", { text: s100(seg.score) }),
      el("span", { class: "seg-tag" }, el("i", { class: dotClass(seg.label) }), SHORT_LABEL[seg.label]),
      el("span", { text: `#${i + 1} · ${seg.words} kelime` }),
      seg.lm_label ? el("span", { class: "seg-second", text: `Gemma: ${SHORT_LABEL[seg.lm_label]}` }) : null,
    );
    doc.append(el("section", { class: `seg seg--${seg.label}`, id: `seg-${i}` }, meta, text));
  });

  $("#result").hidden = false;
  renderTrace();
  renderTraceTable();
  $("#result").scrollIntoView({ behavior: "smooth", block: "start" });
}

/* İz grafiği: metin boyunca bölümlerin AI skoru (0-100, yükseldikçe yapay zekâ) */
function renderTrace() {
  const d = state.lastResult;
  if (!d) return;
  const box = $("#trace");
  const W = box.clientWidth || 800, H = 180;
  const m = { l: 40, r: 8, t: 8, b: 24 };
  const thA = d.thresholds.segment.ai * 100, thH = d.thresholds.segment.human * 100;

  let x0 = 0;
  const spans = d.segments.map((s) => { const span = { s, a: x0, b: x0 + s.words }; x0 += s.words; return span; });
  const total = x0 || 1;
  const X = (w) => m.l + (w / total) * (W - m.l - m.r);
  const Y = (v) => m.t + (1 - v / 100) * (H - m.t - m.b);

  const svg = el("svg:svg", { viewBox: `0 0 ${W} ${H}`, height: H });
  for (const t of [0, 25, 50, 75, 100]) {
    svg.append(el("svg:line", { class: "grid", x1: m.l, x2: W - m.r, y1: Y(t), y2: Y(t) }));
    svg.append(el("svg:text", { x: m.l - 8, y: Y(t) + 4, "text-anchor": "end", text: t }));
  }
  svg.append(el("svg:rect", { class: "band-ai", x: m.l, y: Y(100), width: W - m.l - m.r, height: Y(thA) - Y(100) }));
  svg.append(el("svg:line", { class: "th-ai", x1: m.l, x2: W - m.r, y1: Y(thA), y2: Y(thA) }));
  svg.append(el("svg:line", { class: "th-human", x1: m.l, x2: W - m.r, y1: Y(thH), y2: Y(thH) }));
  svg.append(el("svg:text", { x: m.l, y: H - 4, text: "0" }));
  svg.append(el("svg:text", { x: W - m.r, y: H - 4, "text-anchor": "end", text: `${total} kelime` }));

  let path = "";
  spans.forEach(({ s, a, b }) => {
    if (s.score == null) return;
    const y = Y(s.score * 100);
    path += `${path ? "L" : "M"}${X(a)},${y} L${X(b)},${y} `;
  });
  svg.append(el("svg:path", { class: "trace-line", d: path }));

  const tip = $("#tooltip");
  spans.forEach(({ s, a, b }, i) => {
    if (s.score == null) return;
    const cx = (X(a) + X(b)) / 2, cy = Y(s.score * 100);
    const hit = el("svg:rect", {
      class: "hit", x: X(a), y: m.t, width: Math.max(2, X(b) - X(a)), height: H - m.t - m.b, tabindex: 0,
      "aria-label": `Bölüm ${i + 1}, AI skoru ${s100(s.score)}, ${LABEL[s.label]}`,
    });
    const show = () => {
      tip.replaceChildren(
        el("b", {}, el("i", { class: dotClass(s.label) }), LABEL[s.label]),
        el("span", { text: `Bölüm ${i + 1} · AI skoru ${s100(s.score)} · ${s.words} kelime` }),
        s.lm_label ? el("span", { text: `Gemma: ${SHORT_LABEL[s.lm_label]}` }) : null,
      );
      tip.hidden = false;
      const panel = box.closest(".chart-panel").getBoundingClientRect();
      const r = box.getBoundingClientRect();
      const left = Math.min(r.left - panel.left + cx * (r.width / W) + 12, panel.width - tip.offsetWidth - 8);
      tip.style.left = `${Math.max(8, left)}px`;
      tip.style.top = `${Math.max(8, r.top - panel.top + cy - tip.offsetHeight - 12)}px`;
      hit.classList.add("is-active");
    };
    const hide = () => { tip.hidden = true; hit.classList.remove("is-active"); };
    const go = () => {
      const target = $(`#seg-${i}`);
      target.scrollIntoView({ behavior: "smooth", block: "center" });
      target.classList.add("is-flash");
      setTimeout(() => target.classList.remove("is-flash"), 900);
    };
    hit.addEventListener("mouseenter", show);
    hit.addEventListener("mouseleave", hide);
    hit.addEventListener("focus", show);
    hit.addEventListener("blur", hide);
    hit.addEventListener("click", go);
    hit.addEventListener("keydown", (e) => { if (e.key === "Enter" || e.key === " ") { e.preventDefault(); go(); } });
    svg.append(hit);
    svg.append(el("svg:circle", { class: `mark mark-${s.label}`, cx, cy, r: 5, "pointer-events": "none" }));
  });
  box.replaceChildren(svg);
}

function renderTraceTable() {
  const d = state.lastResult;
  const hasLm = d.segments.some((s) => s.lm_label);
  const rows = d.segments.map((s, i) =>
    el("tr", {},
      el("td", { class: "num", text: i + 1 }),
      el("td", {}, el("i", { class: dotClass(s.label) }), LABEL[s.label]),
      el("td", { class: "num", text: s100(s.score) }),
      hasLm ? el("td", { text: s.lm_label ? SHORT_LABEL[s.lm_label] : "—" }) : null,
      el("td", { class: "num", text: s.words }),
    ));
  $("#trace-table").replaceChildren(el("table", { class: "table" },
    el("thead", {}, el("tr", {},
      el("th", { class: "num", text: "Bölüm" }), el("th", { text: "Sonuç" }), el("th", { class: "num", text: "AI skoru" }),
      hasLm ? el("th", { text: "İkinci görüş" }) : null, el("th", { class: "num", text: "Kelime" }))),
    el("tbody", {}, ...rows)));
}

$("#toggle-table").addEventListener("click", (e) => {
  const on = e.currentTarget.getAttribute("aria-pressed") !== "true";
  e.currentTarget.setAttribute("aria-pressed", on);
  $("#trace-table").hidden = !on;
});

let resizeTimer;
window.addEventListener("resize", () => {
  clearTimeout(resizeTimer);
  resizeTimer = setTimeout(() => { renderTrace(); if (state.meta) renderStrip(state.meta); }, 150);
});

/* ================================================================ VERİ */
async function loadData() {
  try {
    const d = await api("/api/data");
    renderSummary(d.summary);
    renderModel(d.model.classifier);
    const t = await api("/api/train");
    if (t.state === "running") watchTraining();
  } catch (err) {
    $("#save-result").textContent = err.message;
  }
}

function sourceList(src) {
  return Object.entries(src).map(([k, n]) => `${SOURCE_NAME[k] || k} ${n}`).join(" · ") || "henüz yok";
}
function renderSummary(summary) {
  $("#d-human").textContent = summary.human.total;
  $("#d-ai").textContent = summary.ai.total;
  $("#d-human-src").textContent = sourceList(summary.human.sources);
  $("#d-ai-src").textContent = sourceList(summary.ai.sources);
}
function renderModel(meta) {
  if (!meta) {
    $("#d-model").textContent = "eğitilmedi";
    $("#d-model-sub").textContent = "";
    return;
  }
  $("#d-model").textContent = `AUROC ${fmt(meta.auroc)}`;
  $("#d-model-sub").textContent = `${meta.trained_at} · ${meta.n_human} insan + ${meta.n_ai} AI örneği`;
  state.meta = meta;
  renderReport(meta);
}

async function copyText(text, btn) {
  const original = btn.textContent;
  try {
    await navigator.clipboard.writeText(text);
    btn.textContent = "Kopyalandı";
  } catch {
    btn.textContent = "Kopyalanamadı, elle seç";
  }
  setTimeout(() => (btn.textContent = original), 1600);
}
$("#copy-prompt").addEventListener("click", (e) => copyText($("#prompt").textContent, e.currentTarget));
$("#copy-more").addEventListener("click", (e) => {
  copyText(MORE_MESSAGES[state.moreIdx % MORE_MESSAGES.length], e.currentTarget);
  state.moreIdx++;
});

$("#source-picker").addEventListener("click", (e) => {
  const b = e.target.closest("button[data-source]");
  if (!b) return;
  state.source = b.dataset.source;
  $("#source-picker").querySelectorAll("button").forEach((x) => x.setAttribute("aria-pressed", x === b));
});
$("#sample-text").addEventListener("input", updateButtons);

$("#save-sample").addEventListener("click", async () => {
  const out = $("#save-result");
  out.textContent = "Kaydediliyor…";
  try {
    const r = await api("/api/data", {
      method: "POST", headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ text: $("#sample-text").value, source: state.source }),
    });
    out.textContent = `${r.found} metin bulundu · ${r.saved} yeni kaydedildi${r.duplicate ? ` · ${r.duplicate} zaten vardı` : ""}. Modele katmak için "Modeli eğit"e bas.`;
    $("#sample-text").value = "";
    renderSummary(r.summary);
    updateButtons();
  } catch (err) {
    out.textContent = err.message;
  }
});

$("#calibrate").addEventListener("click", async () => {
  try {
    await api("/api/train", { method: "POST" });
    watchTraining();
  } catch (err) {
    $("#cal-status").textContent = err.message;
  }
});

async function watchTraining() {
  state.training = true;
  updateButtons();
  $("#cal-progress").hidden = false;
  while (true) {
    const s = await api("/api/train").catch(() => null);
    if (s) {
      $("#cal-bar").style.width = `${s.progress * 100}%`;
      $("#cal-status").textContent = s.step;
      if (s.state === "done") {
        $("#cal-status").textContent = `Bitti. Model güncellendi (${s.model.classifier.train_seconds} sn).`;
        renderModel(s.model.classifier);
        renderSummary((await api("/api/data")).summary);
        pollStatus();
        break;
      }
      if (s.state === "error") { $("#cal-status").textContent = `Hata: ${s.error}`; break; }
    }
    await new Promise((r) => setTimeout(r, 1000));
  }
  $("#cal-progress").hidden = true;
  state.training = false;
  updateButtons();
}

function renderReport(meta) {
  $("#cal-report").hidden = false;
  renderStrip(meta);
  const th = meta.thresholds.doc;
  const rows = [
    ["Çapraz doğrulama AUROC", fmt(meta.auroc)],
    ["%1 yanlış alarmda yakalanan AI", pct(th.caught_at_threshold)],
    ["Dengeli doğruluk (en iyi eşik)", pct(th.balanced_accuracy)],
    ...Object.entries(meta.unseen_source_auroc || {}).map(([k, v]) => [`Hiç görmediği kaynak: ${SOURCE_NAME[k] || k}`, fmt(v)]),
  ];
  if (meta.lm) rows.push([`İkinci görüş (Gemma, ${meta.lm.method}) AUROC`, fmt(meta.lm.auroc)]);
  $("#methods-table").replaceChildren(
    el("thead", {}, el("tr", {}, el("th", { text: "Ölçüm" }), el("th", { class: "num", text: "Değer" }))),
    el("tbody", {}, ...rows.map(([k, v]) => el("tr", {}, el("td", { text: k }), el("td", { class: "num", text: v })))));

  const srcRows = Object.entries(meta.by_source)
    .sort((a, b) => (a[1].kind === b[1].kind ? b[1].n - a[1].n : a[1].kind === "human" ? -1 : 1))
    .map(([src, c]) => el("tr", {},
      el("td", {}, el("i", { class: `dot dot-${c.kind}` }), SOURCE_NAME[src] || src),
      el("td", { class: "num", text: c.n }),
      el("td", { class: "num", text: c.ai }),
      el("td", { class: "num", text: c.mixed }),
      el("td", { class: "num", text: c.human }),
      el("td", { class: "num", text: c.kind === "human" ? c.ai : c.human }),
      el("td", { class: "num", text: c.auroc == null ? "—" : fmt(c.auroc) })));
  $("#sources-table").replaceChildren(
    el("thead", {}, el("tr", {},
      el("th", { text: "Kaynak" }), el("th", { class: "num", text: "n" }), el("th", { class: "num", text: "AI" }),
      el("th", { class: "num", text: "Belirsiz" }), el("th", { class: "num", text: "İnsan" }),
      el("th", { class: "num", text: "Yanlış" }), el("th", { class: "num", text: "AUROC" }))),
    el("tbody", {}, ...srcRows));
}

/* Dağılım grafiği: her örnek bir nokta (AI skoru 0-100), iki satır */
function renderStrip(meta) {
  const box = $("#strip");
  if (!meta.scores) return;
  const W = box.clientWidth || 800, H = 150;
  const m = { l: 104, r: 8, t: 8, b: 24 };
  const th = meta.thresholds.doc;
  const X = (v) => m.l + (v / 100) * (W - m.l - m.r);
  const rowH = (H - m.t - m.b) / 2;
  const svg = el("svg:svg", { viewBox: `0 0 ${W} ${H}`, height: H });

  for (const t of [0, 25, 50, 75, 100]) {
    svg.append(el("svg:line", { class: "grid", x1: X(t), x2: X(t), y1: m.t, y2: H - m.b }));
    svg.append(el("svg:text", { x: X(t), y: H - 4, "text-anchor": "middle", text: t }));
  }
  svg.append(el("svg:rect", { class: "band-ai", x: X(th.ai * 100), y: m.t, width: X(100) - X(th.ai * 100), height: H - m.t - m.b }));
  svg.append(el("svg:line", { class: "th-ai", x1: X(th.ai * 100), x2: X(th.ai * 100), y1: m.t, y2: H - m.b }));
  svg.append(el("svg:line", { class: "th-human", x1: X(th.human * 100), x2: X(th.human * 100), y1: m.t, y2: H - m.b }));

  const tip = $("#tooltip-strip") || (() => {
    const t = el("div", { class: "tooltip", id: "tooltip-strip", hidden: "" });
    box.closest(".report-chart").append(t);
    return t;
  })();

  [["human", "İnsan"], ["ai", "Yapay zekâ"]].forEach(([kind, name], row) => {
    const cy = m.t + rowH * row + rowH / 2;
    svg.append(el("svg:text", { x: 0, y: cy + 4, text: name }));
    meta.scores[kind].forEach((v, i) => {
      // sabit "jitter": aynı veri her çizimde aynı yerde dursun
      const jitter = (((i * 2654435761) % 1000) / 1000 - 0.5) * rowH * 0.6;
      const c = el("svg:circle", { class: `mark mark-${kind}`, cx: X(v * 100), cy: cy + jitter, r: 4 });
      c.addEventListener("mouseenter", () => {
        tip.replaceChildren(el("b", {}, el("i", { class: `dot dot-${kind}` }), name), el("span", { text: `AI skoru ${s100(v)}` }));
        tip.hidden = false;
        tip.style.left = `${Math.min(X(v * 100) * (box.clientWidth / W) + 12, box.clientWidth - 180)}px`;
        tip.style.top = `${box.offsetTop + cy + jitter - 48}px`;
      });
      c.addEventListener("mouseleave", () => (tip.hidden = true));
      svg.append(c);
    });
  });
  box.replaceChildren(svg);
}

/* ================================================================ başlat */
route();
pollStatus();
