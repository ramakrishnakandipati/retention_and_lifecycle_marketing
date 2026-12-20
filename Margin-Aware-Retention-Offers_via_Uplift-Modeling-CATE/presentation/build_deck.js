// Builds Margin_Aware_Retention_Offers_End_to_End.pptx from outputs/metrics + screenshot crops.
// Usage (from this folder):  npm install && node build_deck.js
const fs = require("fs");
const path = require("path");
process.env.NODE_PATH = path.join(__dirname, "node_modules"); require("module").Module._initPaths();
const pptxgen = require("pptxgenjs");
const SKILL = process.env.PPTX_SKILL_DIR || "C:/Users/RamaKrishna/.claude/skills/synced/c4087e75-6e8c-4493-8472-1adcd2a2603e_2c02675d-fb05-4126-b416-349c05b8005e/pptx";
const { applyTheme } = require(path.join(SKILL, "scripts", "apply_theme.js"));

const D = JSON.parse(fs.readFileSync(path.join(__dirname, "assets", "metrics.json"), "utf8"));
const A = (f) => path.join(__dirname, "assets", f);
const OUT = path.join(__dirname, "Margin_Aware_Retention_Offers_End_to_End.pptx");
const PLOTS = path.join(__dirname, "..", "outputs", "plots");

// ---------------------------------------------------------------- theme
const H = { ink: "1B2430", deep: "0B3C49", teal: "0E7C7B", amber: "F2A541", mist: "EEF3F4", slate: "5B6B7B", line: "D5DDE1",
  green: "2A9D6F", red: "C8413B", violet: "7A5CC7", blue: "2A6FDB", orange: "E08A1E", gold: "E0A81E", grey: "8C96A3", white: "FFFFFF", pale: "DCEFEF" };
const THEME = { name: "Retention Margin", headFontFace: "Cambria", bodyFontFace: "Calibri",
  colors: { dk1: H.ink, lt1: H.white, dk2: H.deep, lt2: H.mist, accent1: H.teal, accent2: H.amber, accent3: H.green, accent4: H.red, accent5: H.violet, accent6: H.slate, hlink: H.teal, folHlink: H.slate } };
const MODELS = ["DragonNet", "TARNet", "X-Learner", "DR-Learner", "CausalForestDML"];
const MCOL = { DragonNet: H.blue, TARNet: H.violet, "X-Learner": H.orange, "DR-Learner": H.green, CausalForestDML: H.red };
const QCOL = { Persuadable: H.green, "Sure Thing": H.gold, "Lost Cause": H.grey, "Sleeping Dog": H.red };
const BEST = D.best;
const M = D.models;
const money = (x, d = 0) => (x < 0 ? "-$" : "$") + Math.abs(x).toLocaleString("en-US", { minimumFractionDigits: d, maximumFractionDigits: d });
const f = (x, d = 3) => (x >= 0 ? "" : "-") + Math.abs(x).toFixed(d);
const sf = (x, d = 3) => (x >= 0 ? "+" : "-") + Math.abs(x).toFixed(d);
const pct = (x, d = 0) => (x * 100).toFixed(d) + "%";
const pol = Object.fromEntries(D.policies.map((p) => [p.policy, p]));
const P_BL = pol["Blanket Discount (Treat All)"], P_CH = pol["Churn-Risk Targeting"], P_NV = pol["Naive Uplift (tau_R>0)"], P_ST = pol["Margin-Aware Guardrailed (pi*)"];

const pres = new pptxgen();
pres.layout = "LAYOUT_WIDE"; // 13.33 x 7.5
pres.theme = { headFontFace: THEME.headFontFace, bodyFontFace: THEME.bodyFontFace };
pres.title = "Margin-Aware Retention Offers via Uplift Modeling (CATE): End-to-End";
pres.author = "Retention analytics";
const C = pres.SchemeColor;

// ---------------------------------------------------------------- layouts
pres.defineSlideMaster({ title: "TITLE_DARK", background: { color: C.text2 }, objects: [
  { placeholder: { options: { name: "title", type: "title", x: 0.8, y: 1.9, w: 11.7, h: 1.9, fontFace: "Cambria", fontSize: 46, bold: true, color: C.background1, valign: "bottom", align: "left", margin: 0 }, text: "" } },
  { placeholder: { options: { name: "body", type: "body", x: 0.8, y: 4.0, w: 11.7, h: 1.2, fontFace: "Calibri", fontSize: 20, color: "BFE3E1", valign: "top", margin: 0 }, text: "" } },
] });
pres.defineSlideMaster({ title: "SECTION_DARK", background: { color: C.text2 }, objects: [
  { placeholder: { options: { name: "title", type: "title", x: 0.8, y: 2.5, w: 11.7, h: 1.2, fontFace: "Cambria", fontSize: 44, bold: true, color: C.background1, valign: "bottom", align: "left", margin: 0 }, text: "" } },
  { placeholder: { options: { name: "body", type: "body", x: 0.8, y: 3.85, w: 11.0, h: 1.5, fontFace: "Calibri", fontSize: 20, color: "BFE3E1", valign: "top", margin: 0 }, text: "" } },
] });
pres.defineSlideMaster({ title: "CONTENT", background: { color: C.background1 },
  objects: [
    { placeholder: { options: { name: "title", type: "title", x: 0.6, y: 0.35, w: 12.1, h: 0.85, fontFace: "Cambria", fontSize: 30, bold: true, color: C.text2, valign: "middle", align: "left", margin: 0 }, text: "" } },
    { text: { text: "Margin-Aware Retention Offers  |  Uplift Modeling (CATE)  |  End-to-End", options: { x: 0.6, y: 7.05, w: 8, h: 0.3, fontFace: "Calibri", fontSize: 10, color: C.accent6, margin: 0 } } },
  ],
  slideNumber: { x: 12.2, y: 7.05, w: 0.55, h: 0.3, fontFace: "Calibri", fontSize: 10, color: C.accent6, align: "right" } });

// ---------------------------------------------------------------- registry for the TOC
const sections = [];
let curSection = null;
function addSection(title) { curSection = { title, first: pres.slides.length + 1, items: [] }; sections.push(curSection); pres.addSection({ title }); }
function content(title, notes) {
  const s = pres.addSlide({ masterName: "CONTENT", sectionTitle: curSection.title });
  s.addText(title, { placeholder: "title" });
  if (notes) s.addNotes(notes);
  curSection.items.push({ title, n: pres.slides.length });
  return s;
}
function divider(title, sub, n) {
  const s = pres.addSlide({ masterName: "SECTION_DARK", sectionTitle: curSection.title });
  s.addText(title, { placeholder: "title" });
  s.addText(sub, { placeholder: "body" });
  return s;
}

// ---------------------------------------------------------------- helpers
const shadow = () => ({ type: "outer", color: "000000", opacity: 0.12, blur: 6, offset: 2, angle: 90 });
function runs(text, o = {}) { const L = text.split("\n"); return L.map((l, i) => ({ text: l, options: Object.assign({}, o, { breakLine: i < L.length - 1 }) })); }
function card(s, x, y, w, h, o = {}) {
  s.addShape(pres.ShapeType.roundRect, { x, y, w, h, rectRadius: 0.08, fill: { color: o.fill || H.mist }, line: { color: o.line || o.fill || H.mist, width: 0.75 }, shadow: o.shadow ? shadow() : undefined, objectName: o.name || "card" });
}
function txt(s, t, x, y, w, h, o = {}) {
  s.addText(t, Object.assign({ x, y, w, h, fontFace: "Calibri", fontSize: 14, color: H.ink, valign: "top", margin: 0.04, isTextBox: true }, o));
}
function bullets(s, items, x, y, w, h, o = {}) {
  const runs = items.map((it, i) => {
    const last = i === items.length - 1;
    if (typeof it === "string") return { text: it, options: { bullet: { indent: 16 }, breakLine: !last, paraSpaceAfter: 6 } };
    return { text: it.text, options: Object.assign({ bullet: { indent: 16 }, breakLine: !last, paraSpaceAfter: 6 }, it.options || {}) };
  });
  txt(s, runs, x, y, w, h, Object.assign({ fontSize: 14 }, o));
}
function stat(s, x, y, w, big, label, sub, color) {
  card(s, x, y, w, 1.35, { fill: H.white, line: H.line, shadow: true, name: "stat" });
  txt(s, big, x + 0.1, y + 0.08, w - 0.2, 0.62, { fontSize: 28, bold: true, fontFace: "Cambria", color: color || H.teal, valign: "middle" });
  txt(s, label, x + 0.1, y + 0.7, w - 0.2, 0.3, { fontSize: 12, bold: true, color: H.ink });
  if (sub) txt(s, sub, x + 0.1, y + 1.0, w - 0.2, 0.3, { fontSize: 11, color: H.slate });
}
function flow(s, nodes, x, y, w, h, color) {
  const n = nodes.length, gap = 0.32, bw = (w - gap * (n - 1)) / n;
  nodes.forEach((nd, i) => {
    const bx = x + i * (bw + gap);
    s.addShape(pres.ShapeType.roundRect, { x: bx, y, w: bw, h, rectRadius: 0.1, fill: { color: H.white }, line: { color, width: 1.5 }, shadow: shadow(), objectName: "flow node" });
    txt(s, [{ text: nd[0], options: { bold: true, fontSize: 13, color, breakLine: true } }].concat(runs(nd[1], { fontSize: 11, color: H.ink })), bx + 0.05, y + 0.05, bw - 0.1, h - 0.1, { valign: "middle", align: "center" });
    if (i < n - 1) s.addShape(pres.ShapeType.rightArrow, { x: bx + bw + 0.04, y: y + h / 2 - 0.11, w: gap - 0.08, h: 0.22, fill: { color: H.slate }, line: { color: H.slate, width: 0.5 }, objectName: "arrow" });
  });
}
function hdr(t, o = {}) { return { text: t, options: Object.assign({ bold: true, color: H.white, fill: { color: H.deep }, align: "left", valign: "middle" }, o) }; }
function cell(t, o = {}) { return { text: String(t), options: Object.assign({ valign: "middle" }, o) }; }
function table(s, rows, x, y, w, colW, o = {}) {
  s.addTable(rows, Object.assign({ x, y, w, colW, fontFace: "Calibri", fontSize: 12, color: H.ink, border: { type: "solid", pt: 0.5, color: H.line }, margin: [0.03, 0.08, 0.03, 0.08], autoPage: false }, o));
}
function chartBase(extra) {
  return Object.assign({ catAxisLabelColor: H.slate, valAxisLabelColor: H.slate, catAxisLabelFontFace: "Calibri", valAxisLabelFontFace: "Calibri", catAxisLabelFontSize: 11, valAxisLabelFontSize: 11,
    valGridLine: { color: H.line, size: 0.5 }, catGridLine: { style: "none" }, showTitle: true, titleFontFace: "Calibri", titleFontSize: 13, titleColor: H.ink,
    dataLabelFontFace: "Calibri", dataLabelFontSize: 11, dataLabelColor: H.ink, legendFontFace: "Calibri", legendFontSize: 11, legendColor: H.slate }, extra);
}
// aspect-preserving image using sizes from a small manifest
const SZ = JSON.parse(fs.readFileSync(path.join(__dirname, "assets", "sizes.json"), "utf8"));
function pic(s, file, x, y, w, h, alt) {
  const [iw, ih] = SZ[file]; const r = Math.min(w / iw, h / ih); const pw = iw * r, ph = ih * r;
  s.addShape(pres.ShapeType.roundRect, { x: x + (w - pw) / 2 - 0.04, y: y + (h - ph) / 2 - 0.04, w: pw + 0.08, h: ph + 0.08, rectRadius: 0.05, fill: { color: H.white }, line: { color: H.line, width: 1 }, shadow: shadow(), objectName: "screenshot frame" });
  s.addImage({ path: A(file), x: x + (w - pw) / 2, y: y + (h - ph) / 2, w: pw, h: ph, altText: alt, objectName: alt });
}
function callout(s, x, y, w, h, title, body, color) {
  card(s, x, y, w, h, { fill: H.white, line: color || H.teal, shadow: true });
  txt(s, [{ text: title, options: { bold: true, fontSize: 14, color: color || H.teal, breakLine: true } }, { text: body, options: { fontSize: 13, color: H.ink } }], x + 0.12, y + 0.08, w - 0.24, h - 0.16, { valign: "top" });
}

// ================================================================= 1 TITLE
{
  const s = pres.addSlide({ masterName: "TITLE_DARK" });
  s.addText("Margin-Aware Retention Offers via Uplift Modeling (CATE)", { placeholder: "title" });
  s.addText("End-to-end flow, stage metrics, model comparison and scenario stories\nGPU-accelerated causal ML  |  Flask API  |  Streamlit  |  local Qwen3-VL", { placeholder: "body" });
  s.addNotes("Opening. One sentence: we stop paying discounts to people who would renew anyway, and we can prove it on a randomized holdout.");
  txt(s, "All results are from synthetic data with known ground truth, evaluated on a held-out randomized (RCT) cohort.", 0.8, 6.4, 11.5, 0.5, { fontSize: 14, color: "BFE3E1", italic: true });
}
// ================================================================= 2 TOC (filled at the end)
curSection = { title: "Front matter", first: 1, items: [] }; sections.push(curSection); pres.addSection({ title: "Front matter" });
const tocSlide = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Front matter" });
tocSlide.addText("Table of contents", { placeholder: "title" });

// ================================================================= 3 EXEC SUMMARY
{
  const s = content("Executive summary", "Problem, approach, result. The headline number is the paired difference versus the alternatives, not the unpaired intervals.");
  txt(s, [{ text: "The problem", options: { bold: true, color: H.teal, fontSize: 16, breakLine: true } },
    { text: "A blanket 20% renewal discount pays every customer, including the 35% who would renew anyway and the 12% who unsubscribe when pushed.", options: { fontSize: 14 } }], 0.6, 1.45, 5.9, 1.4);
  txt(s, [{ text: "The approach", options: { bold: true, color: H.teal, fontSize: 16, breakLine: true } },
    { text: "Estimate each customer's causal effect on net contribution margin (CATE) with five GPU models, then send an offer only if the effect is positive, reliably so (LCB), above a margin floor, and outside a 5% ghost holdout.", options: { fontSize: 14 } }], 0.6, 2.95, 5.9, 1.7);
  txt(s, [{ text: "The evidence", options: { bold: true, color: H.teal, fontSize: 16, breakLine: true } },
    { text: `On ${D.n_test.toLocaleString()} randomized test customers the margin-aware policy earns ${money(P_ST.dr_lift_per_customer, 2)} per customer while treating ${pct(P_ST.treat_rate, 0)}; blanket discounting loses ${money(Math.abs(P_BL.dr_lift_per_customer), 2)}.`, options: { fontSize: 14 } }], 0.6, 4.75, 5.9, 1.5);
  stat(s, 7.0, 1.45, 2.7, money(P_ST.dr_lift_per_customer, 2), "π* lift per customer", `95% CI ${f(P_ST.lift_ci_lo, 2)} to ${f(P_ST.lift_ci_hi, 2)}`, H.green);
  stat(s, 10.0, 1.45, 2.7, money(P_BL.dr_lift_per_customer, 2), "Blanket 20% per customer", `${money(P_BL.dr_total_lift)} total on the test cohort`, H.red);
  stat(s, 7.0, 3.0, 2.7, pct(P_ST.treat_rate, 1), "Customers offered", "vs 100% for blanket", H.teal);
  stat(s, 10.0, 3.0, 2.7, `${P_ST.roi.toFixed(2)}x`, "Campaign ROI", `blanket ${P_BL.roi.toFixed(2)}x`, H.teal);
  card(s, 7.0, 4.65, 5.7, 1.6, { fill: H.pale });
  txt(s, [{ text: "Paired difference of π* over each alternative (DR-OPE, 95% CI)", options: { bold: true, fontSize: 13, color: H.deep, breakLine: true } },
    { text: "vs blanket  +8.31  (7.67, 8.95)", options: { fontSize: 13, breakLine: true } }, { text: "vs churn-risk  +0.74  (0.30, 1.20)", options: { fontSize: 13, breakLine: true } }, { text: "vs naive uplift  +0.83  (0.30, 1.33)", options: { fontSize: 13 } }], 7.15, 4.72, 5.4, 1.5);
}
// ================================================================= 4 PROBLEM
{
  const s = content("The business problem: who should get the discount?", "Cannibalization: the discount cost is paid by all redeemers, not only the incremental ones.");
  const rows = [[hdr("Archetype"), hdr("Share"), hdr("Baseline renewal"), hdr("Offer effect on renewal"), hdr("Effect on net margin"), hdr("Right action")],
    [cell("Persuadable", { bold: true, color: H.green }), cell("~25%"), cell("moderate (0.28 to 0.55)"), cell("+0.18 to +0.35"), cell("positive if effect and margin are high"), cell("Offer", { bold: true })],
    [cell("Sure Thing", { bold: true, color: "9A7400" }), cell("~35%"), cell("above 0.80"), cell("about 0"), cell("strongly negative (pays everyone)"), cell("Suppress", { bold: true })],
    [cell("Lost Cause", { bold: true, color: H.slate }), cell("~28%"), cell("low (below 0.35)"), cell("about 0"), cell("small negative"), cell("Suppress", { bold: true })],
    [cell("Sleeping Dog", { bold: true, color: H.red }), cell("~12%"), cell("moderate"), cell("-0.15 to -0.05 (unsubscribes)"), cell("very negative"), cell("Suppress", { bold: true })]];
  table(s, rows, 0.6, 1.45, 12.1, [1.7, 0.9, 2.1, 2.7, 3.0, 1.7], { fontSize: 13, rowH: 0.5 });
  callout(s, 0.6, 4.2, 5.9, 2.4, "Economic identity", "Net lift = τ_R · (M − C) − P0 · C.  The incentive cost C is paid by every redeemer. A 95%-baseline customer with a +1-point effect still costs the full discount: that is why Sure Things lose money.", H.teal);
  callout(s, 6.8, 4.2, 5.9, 2.4, "Why churn models are not enough", "A churn model targets people likely to leave, but cannot tell whether an offer changes their mind. Lost Causes and Sleeping Dogs look 'at risk' and absorb discounts without benefit. Uplift modeling asks the causal question: what changes if we offer?", H.amber);
}
// ================================================================= 5 HIGH-LEVEL FLOW (documentation view)
{
  const s = content("High-level end-to-end flow", "This is the same six-stage flow as README section 2 and Tab 6 of the app. Each stage writes artifacts the next one reads.");
  const st = [["1 Data and features", "50k customers, RCT + observational, 10 features"], ["2 Causal models", "5 GPU models, cross-fitted, uncertainty"], ["3 Evaluation", "Qini, AUUC, deciles, DR-OPE on RCT"], ["4 Guardrails", "τ>0, LCB, margin floor, ghost holdout"], ["5 Offer copy", "Local Qwen3-VL + compliance audit"], ["6 Serving", "Flask API, Streamlit, simulator"]];
  const cols = [H.blue, H.violet, H.orange, H.green, H.red, H.slate];
  st.forEach((a, i) => {
    const x = 0.6 + i * 2.05;
    s.addShape(pres.ShapeType.roundRect, { x, y: 1.5, w: 1.85, h: 1.7, rectRadius: 0.1, fill: { color: H.white }, line: { color: cols[i], width: 2 }, shadow: shadow(), objectName: "stage box" });
    txt(s, [{ text: a[0], options: { bold: true, fontSize: 14, color: cols[i], breakLine: true } }, { text: a[1], options: { fontSize: 12 } }], x + 0.08, 1.58, 1.69, 1.55, { valign: "middle", align: "center" });
    if (i < 5) s.addShape(pres.ShapeType.rightArrow, { x: x + 1.87, y: 2.25, w: 0.16, h: 0.22, fill: { color: H.slate }, line: { color: H.slate, width: 0.5 }, objectName: "arrow" });
  });
  const art = [["customers.parquet\nground_truth.parquet\n(feature_viz/)"], ["models/*.pt, *.joblib\nregistry.json\nrct_test_predictions"], ["model_comparison.json\nplots/*.png (300 DPI)"], ["guardrails.py\nholdout_audit.jsonl"], ["llm_copywriter.py\ntemplate fallback"], ["/health, /methodology\n/score/*, /simulate\nStreamlit 6 tabs"]];
  txt(s, "Artifacts written at each stage (outputs/)", 0.6, 3.4, 8, 0.35, { fontSize: 14, bold: true, color: H.deep });
  art.forEach((a, i) => { const x = 0.6 + i * 2.05; card(s, x, 3.8, 1.85, 1.25, { fill: H.mist }); txt(s, a[0], x + 0.06, 3.84, 1.73, 1.17, { fontSize: 11, valign: "middle", align: "center" }); });
  card(s, 0.6, 5.3, 12.1, 1.4, { fill: H.pale });
  txt(s, [{ text: "How to read the flow: ", options: { bold: true, color: H.deep } }, { text: "models are trained only on the confounded observational split; model selection uses the RCT-validation cohort; every reported metric uses the untouched RCT test cohort. Ground truth exists only because the data is synthetic and is used for verification, never for fitting. One command, ./run_e2e.sh, executes all stages (about 5.5 minutes on an RTX 3090).", options: {} }], 0.8, 5.38, 11.7, 1.25, { fontSize: 14, valign: "middle" });
}
// ================================================================= 6 DOCUMENTATION MAP
{
  const s = content("Documentation at a glance", "Where each question is answered. The methodology endpoint and the README read the same equation registry, so they cannot drift.");
  const rows = [[hdr("Document / surface"), hdr("Where"), hdr("What it covers")],
    [cell("README.md", { bold: true }), cell("repo root"), cell("Business problem, Mermaid architecture and guardrail flowchart, math appendix, setup (CUDA 13.2, venv/conda, Qwen3-VL), curl examples with real outputs, results, limitations")],
    [cell("configs/config.yaml", { bold: true }), cell("configs/"), cell("Every tunable: discount tiers, margin floor, LCB alpha, ghost holdout %, quadrant thresholds, model hyperparameters")],
    [cell("Swagger UI", { bold: true }), cell("/apidocs"), cell("Interactive contract for /health, /score/single, /score/batch, /policy/simulate, /llm/audit-banner")],
    [cell("Methodology endpoint", { bold: true }), cell("GET /api/v1/methodology"), cell("LaTeX equations, identification assumptions, quadrant rules, active guardrail thresholds (single source: math_formulas.py)")],
    [cell("Streamlit Tab 5 and Tab 6", { bold: true }), cell("src/ui/"), cell("Rendered equations and live API tester; the end-to-end flow with per-stage metrics and worked examples")],
    [cell("Metrics and plots", { bold: true }), cell("outputs/metrics, outputs/plots"), cell("model_comparison.json (all models, all metrics), 300-DPI figures, decile calibration, screenshots")],
    [cell("Tests", { bold: true }), cell("tests/"), cell("20 pytest checks as executable spec (recovery, leakage, guardrails, API) and a Playwright check of all 6 tabs")],
    [cell("This deck", { bold: true }), cell("presentation/"), cell("Narrative version of the above; build_deck.js regenerates it from the metrics files")]];
  table(s, rows, 0.6, 1.45, 12.1, [2.6, 2.5, 7.0], { fontSize: 12, rowH: 0.56 });
}
// ================================================================= 7 OVERALL METRICS
{
  const s = content("Overall results: only the guardrailed policy makes money", "DR-OPE on the randomized test cohort. Unpaired intervals overlap for churn and naive; the paired comparison on the previous slide is the right test.");
  stat(s, 0.6, 1.45, 2.35, money(P_ST.dr_lift_per_customer, 2), "π* lift / customer", `CI ${f(P_ST.lift_ci_lo, 2)} to ${f(P_ST.lift_ci_hi, 2)}`, H.green);
  stat(s, 3.1, 1.45, 2.35, money(P_ST.dr_total_lift), "π* total on test", `n = ${D.n_test.toLocaleString()}`, H.green);
  stat(s, 0.6, 3.0, 2.35, pct(P_ST.treat_rate, 1), "Offer rate", "blanket treats 100%", H.teal);
  stat(s, 3.1, 3.0, 2.35, `${P_ST.roi.toFixed(2)}x`, "Campaign ROI", `blanket ${P_BL.roi.toFixed(2)}x`, H.teal);
  stat(s, 0.6, 4.55, 2.35, money(P_BL.cannibalized_margin - P_ST.cannibalized_margin), "Cannibalized margin saved", "86% less than blanket", H.amber);
  stat(s, 3.1, 4.55, 2.35, money(P_ST.oracle_lift_per_customer, 2), "Oracle on same customers", "uses true effects", H.slate);
  const cats = ["Blanket 20%", "Churn-risk", "Naive uplift", "Margin-aware π*"];
  s.addChart(pres.charts.BAR, [{ name: "Net margin lift ($/customer)", labels: cats, values: [P_BL, P_CH, P_NV, P_ST].map((p) => +p.dr_lift_per_customer.toFixed(3)) }],
    chartBase({ x: 5.7, y: 1.4, w: 7.0, h: 4.0, barDir: "col", chartColors: [H.grey, H.gold, H.orange, H.green], showValue: true, dataLabelPosition: "outEnd", dataLabelFormatCode: "$0.00", valAxisLabelFormatCode: "$0.0", showLegend: false, title: "Net margin lift per customer vs sending nothing (DR-OPE)", barGapWidthPct: 60 }));
  txt(s, `Treated: blanket 100%, churn-risk ${pct(P_CH.treat_rate)}, naive uplift ${pct(P_NV.treat_rate)}, π* ${pct(P_ST.treat_rate)}.  95% CIs: blanket ${f(P_BL.lift_ci_lo, 2)} to ${f(P_BL.lift_ci_hi, 2)}; churn ${f(P_CH.lift_ci_lo, 2)} to ${f(P_CH.lift_ci_hi, 2)}; naive ${f(P_NV.lift_ci_lo, 2)} to ${f(P_NV.lift_ci_hi, 2)}; π* ${f(P_ST.lift_ci_lo, 2)} to ${f(P_ST.lift_ci_hi, 2)}.`, 5.7, 5.5, 7.0, 1.2, { fontSize: 12, color: H.slate });
}
// ================================================================= 8 METRICS MAP
{
  const s = content("Metrics map: flow level and stage level", "Flow-level metrics answer 'did the business improve'. Stage-level metrics answer 'is this stage healthy', so a failure can be located.");
  const L = (t, c) => cell(t, { bold: true, color: H.white, fill: { color: c }, align: "left" });
  const rows = [[hdr("Level"), hdr("Metric"), hdr("This run"), hdr("What it tells you")],
    [L("Flow", H.deep), cell("π* net-margin lift / customer"), cell(`${money(P_ST.dr_lift_per_customer, 2)} (blanket ${money(P_BL.dr_lift_per_customer, 2)})`), cell("End result vs the baseline practice")],
    [L("Flow", H.deep), cell("ROI, offer rate, cannibalization saved"), cell(`${P_ST.roi.toFixed(2)}x, ${pct(P_ST.treat_rate, 1)}, ${money(P_BL.cannibalized_margin - P_ST.cannibalized_margin)}`), cell("Efficiency of the spend")],
    [L("Stage 1 Data", H.blue), cell("Confounding gap, RCT covariate balance"), cell("-25.5% naive vs +6.4% true; max SMD 0.023"), cell("Observational data is biased; RCT is balanced")],
    [L("Stage 2 Models", H.violet), cell("corr(τ̂_R, truth), RMSE, CI coverage, train s"), cell(`${M[BEST].corr_r.toFixed(3)}, ${M[BEST].rmse_r.toFixed(3)}, ${pct(M[BEST].cov)}, ${M[BEST].train_s.toFixed(0)} s (${BEST})`), cell("Can the model recover the true effect, and know its own uncertainty")],
    [L("Stage 3 Evaluation", H.orange), cell("Qini, AUUC, decile calibration, DR-OPE"), cell(`Qini ${Math.round(M[BEST].qini).toLocaleString()}; top decile +$5.60 observed`), cell("Does the ranking pay off on randomized data")],
    [L("Stage 4 Guardrails", H.green), cell("Funnel pass rates, ghost holdout count"), cell("6,934 → 1,573 → 1,180 → 1,120 offers; 60 held out"), cell("Which rule removes whom")],
    [L("Stage 5 Copy", H.red), cell("Audit accuracy, fallback behaviour"), cell("7 of 7 probe strings; template when LLM offline"), cell("No unauthorized offer reaches a customer")],
    [L("Stage 6 Serving", H.slate), cell("Portfolio net margin and ROI by discount depth"), cell("+$88.9k at 10%, +$45.6k at 20% (50k customers)"), cell("Scales to the full base; depth sensitivity")]];
  table(s, rows, 0.6, 1.45, 12.1, [1.9, 3.5, 3.9, 2.8], { fontSize: 12, rowH: 0.6 });
}

// ================================================================= SECTION: stages
addSection("Stage-by-stage flow");
divider("Stage-by-stage flow", "Six stages, each with a flow diagram, stage metrics and worked examples. Three real customers are tracked end to end: A (Persuadable, offered), B (Sure Thing, suppressed), C (Sleeping Dog, suppressed).");
// ---- stage 1
{
  const s = content("Stage 1: data and features", "Naive comparison in the observational cohort gets the sign wrong: treated customers were chosen because they looked inactive, so they renew less. This is why we need causal methods and an RCT to evaluate.");
  flow(s, [["Synthetic generator", "50,000 customers\n4 archetypes"], ["Assignment", "20% RCT (p = 0.5)\n80% historical rule"], ["Raw behaviour logs", "orders, revenue, COGS,\nemails, loyalty points"], ["Feature engineering", "10 features\n+ M, G, C economics"], ["Splits", "obs_train · obs_val\nrct_val · rct_test"]], 0.6, 1.45, 12.1, 1.2, H.blue);
  stat(s, 0.6, 2.95, 2.85, "-25.5%", "Naive observed effect", "wrong sign: confounded", H.red);
  stat(s, 3.65, 2.95, 2.85, "+6.4%", "True average effect", "synthetic ground truth", H.green);
  stat(s, 6.7, 2.95, 2.85, "35.2%", "Treated by historical rule", "inactive / deal-prone first", H.teal);
  stat(s, 9.75, 2.95, 2.95, "0.023", "RCT max |SMD|", "treatment balanced by design", H.teal);
  const rows = [[hdr("Split"), hdr("Rows"), hdr("Used for")],
    [cell("obs_train"), cell("34,081"), cell("fit every model (confounded, observational)")], [cell("obs_val"), cell("6,014"), cell("early stopping for the neural models")],
    [cell("rct_val"), cell("2,971"), cell("model selection (randomized)")], [cell("rct_test"), cell("6,934"), cell("all reported metrics (randomized, untouched)")]];
  table(s, rows, 0.6, 4.6, 7.2, [1.6, 1.2, 4.4], { fontSize: 12, rowH: 0.42 });
  callout(s, 8.1, 4.6, 4.6, 2.1, "Archetype mix (Persuadable / Sure / Lost / Dog)", "25 / 35 / 28 / 12 %. Features: price elasticity, discount sensitivity, 12-month gross margin, basket revenue, return rate, purchase-interval acceleration, recency, email open velocity, unsubscribe risk, loyalty progress.", H.blue);
}
{
  const s = content("Stage 1 examples: raw log to engineered feature", "Customers A and B are the tracked examples. Both are real rows of the test cohort.");
  const rows = [[hdr("Raw log → feature"), hdr("A: Persuadable"), hdr("B: Sure Thing")],
    [cell("revenue_12m / orders_12m → basket"), cell("1,310 / 11 → $119.1"), cell("1,073 / 11 → $97.5")],
    [cell("(revenue − COGS) / revenue → gross margin"), cell("68.6%"), cell("36.5%")],
    [cell("promo Δqty / Δprice → price elasticity"), cell("0.54 / −0.29 → 1.88"), cell("0.13 / −0.11 → 1.22")],
    [cell("emails opened (8 wk) / 8 → open velocity"), cell("15 / 8 → 1.88"), cell("16 / 8 → 2.00")],
    [cell("visits + 3·complaints → unsubscribe risk"), cell("0 + 3·0 → 0.00"), cell("0 + 3·0 → 0.00")],
    [cell("M = basket × margin", { bold: true }), cell("$81.71", { bold: true }), cell("$35.60", { bold: true })],
    [cell("C = 20% × basket", { bold: true }), cell("$23.81", { bold: true }), cell("$19.50", { bold: true })]];
  table(s, rows, 0.6, 1.5, 7.6, [3.6, 2.0, 2.0], { fontSize: 13, rowH: 0.52 });
  callout(s, 8.5, 1.5, 4.2, 2.3, "Why M and C matter", "Margin M and cost C are known per customer, so the models only have to learn the renewal effect and baseline; the margin effect is composed algebraically.", H.blue);
  callout(s, 8.5, 4.0, 4.2, 2.3, "Reading A vs B", "A earns $81.71 per renewal and pays $23.81 to be offered: room to profit. B earns $35.60 and would pay $19.50 for a renewal that was nearly certain: the offer destroys margin.", H.amber);
}
// ---- stage 2
{
  const s = content("Stage 2: the five causal models", "TARNet is DragonNet without the propensity head and targeted regularization. All learners estimate the renewal effect tau_R; margin is composed from it.");
  const g = (t, o = {}) => cell(t, Object.assign({ fontSize: 11 }, o));
  const hm = (n) => hdr(n, { color: H.white, fill: { color: MCOL[n] }, fontSize: 12, align: "center" });
  const rows = [[hdr("", { fontSize: 12 }), ...MODELS.map(hm)],
    [g("Family", { bold: true }), g("Neural: shared trunk, propensity head, Q0/Q1 heads, learnable ε"), g("Neural: shared trunk and two outcome heads (no propensity, no ε)"), g("Meta-learner: μ0/μ1 → imputed effects → blend by e(x)"), g("Meta-learner: cross-fitted doubly robust pseudo-outcome → regressor"), g("Honest forest on residualised Y and T (Robinson / DML)")],
    [g("Runs on", { bold: true }), g("PyTorch CUDA, bf16 autocast, cosine LR"), g("PyTorch CUDA, bf16 autocast"), g("XGBoost hist, device=cuda"), g("XGBoost hist, device=cuda"), g("EconML + XGBoost CUDA nuisances")],
    [g("Uncertainty", { bold: true }), g("5-member ensemble × 10 MC-dropout passes"), g("same ensemble scheme"), g("8 bootstrap refits"), g("8 bootstrap refits"), g("asymptotic CIs (effect_interval)")],
    [g("Strength", { bold: true }), g("Best-calibrated effect sizes (r = 0.972); uses propensity signal"), g("Nearly as good; simpler"), g("Fast; robust to imbalanced arms"), g("Doubly robust to nuisance errors"), g("Fastest (12 s); principled CIs; top test lift")],
    [g("Watch-out", { bold: true }), g("Slowest (65 s); intervals are heuristic"), g("No targeted regularization"), g("Noisier effects; coverage 82%"), g("Noisiest effects (r = 0.825); coverage 82%"), g("Lost on validation; coverage 89%")]];
  table(s, rows, 0.6, 1.45, 12.1, [1.3, 2.16, 2.16, 2.16, 2.16, 2.16], { fontSize: 11, rowH: [0.45, 0.95, 0.7, 0.6, 0.85, 0.8] });
  txt(s, "Shared nuisance models (XGBoost CUDA): P0 = P(renew | no offer) from control customers; μ0, μ1 = net-margin outcome models used by DR-OPE. Selection: highest DR-OPE value of π* on the RCT-validation cohort.", 0.6, 6.0, 12.1, 0.8, { fontSize: 13, color: H.slate });
}
{
  const s = content("Stage 2 metrics: effect recovery and uncertainty", "Correlation and RMSE compare each model's tau_R estimate with the synthetic truth on the test cohort. Coverage is the share of true effects inside the model's 95% interval.");
  s.addChart(pres.charts.BAR, [{ name: "Training time (s)", labels: MODELS, values: MODELS.map((m) => +M[m].train_s.toFixed(1)) }],
    chartBase({ x: 0.6, y: 1.4, w: 5.0, h: 3.4, barDir: "col", chartColors: MODELS.map((m) => MCOL[m]), showValue: true, dataLabelPosition: "outEnd", dataLabelFormatCode: "0", showLegend: false, title: "Training time (s)", barGapWidthPct: 50 }));
  s.addChart(pres.charts.BAR, [{ name: "corr(τ̂_R, truth)", labels: MODELS, values: MODELS.map((m) => +M[m].corr_r.toFixed(3)) }, { name: "95% CI coverage", labels: MODELS, values: MODELS.map((m) => +M[m].cov.toFixed(2)) }],
    chartBase({ x: 5.8, y: 1.4, w: 6.9, h: 3.4, barDir: "col", chartColors: [H.deep, H.amber], showValue: true, dataLabelPosition: "outEnd", dataLabelFormatCode: "0.00", showLegend: true, legendPos: "b", valAxisMaxVal: 1.1, valAxisMinVal: 0, title: "Effect recovery and interval coverage", barGapWidthPct: 50 }));
  const rows = [[hdr("Model"), hdr("Train s"), hdr("corr(τ̂_R, truth)"), hdr("RMSE τ_R"), hdr("corr(τ̂_margin, truth)"), hdr("95% CI coverage")]].concat(
    MODELS.map((m) => [cell(m + (m === BEST ? "  ★" : ""), { bold: true, color: MCOL[m] }), cell(M[m].train_s.toFixed(0)), cell(M[m].corr_r.toFixed(3)), cell(M[m].rmse_r.toFixed(3)), cell(M[m].corr_m.toFixed(3)), cell(pct(M[m].cov))]));
  table(s, rows, 0.6, 4.95, 12.1, [3.0, 1.4, 2.2, 1.7, 2.3, 1.5], { fontSize: 12, rowH: 0.31 });
}
{
  const s = content("Stage 2 examples: A, C and B across all five models", "Estimates are renewal-uplift tau_R with a 1.96-sigma interval. A is a strong responder, C is harmed by the offer, B is indifferent.");
  const ex = { A: [0.293, [".315 ± .063", ".302 ± .079", ".418 ± .158", ".367 ± .209", ".313 ± .036"]], C: [-0.120, ["−.100 ± .139", "−.113 ± .123", "−.079 ± .113", "−.094 ± .236", "−.080 ± .084"]], B: [0.013, ["−.011 ± .052", "−.007 ± .031", "−.021 ± .064", "−.059 ± .149", "+.007 ± .048"]] };
  const lab = { A: "A · Persuadable", C: "C · Sleeping Dog", B: "B · Sure Thing" };
  const rows = [[hdr("Customer"), hdr("Truth τ_R", { align: "center" }), ...MODELS.map((m) => hdr(m, { align: "center", fill: { color: MCOL[m] } }))]];
  ["A", "C", "B"].forEach((k) => rows.push([cell(lab[k], { bold: true }), cell(sf(ex[k][0]), { align: "center", bold: true }), ...ex[k][1].map((t) => cell(t.startsWith(".") ? "+" + t : t, { align: "center" }))]));
  table(s, rows, 0.6, 1.5, 12.1, [1.9, 1.3, 1.78, 1.78, 1.78, 1.78, 1.78], { fontSize: 13, rowH: 0.62 });
  callout(s, 0.6, 4.1, 3.9, 2.5, "What the models agree on", "All five give A a clearly positive effect, C a negative one and B about zero: the ranking that drives the decision is stable across model families.", H.green);
  callout(s, 4.7, 4.1, 3.9, 2.5, "Where they differ", "Interval width. The forest is tightest for A (±0.036); the DR-Learner is widest (±0.209), so its lower bound would block more offers.", H.orange);
  callout(s, 8.8, 4.1, 3.9, 2.5, "Why width matters", "The guardrail uses the lower bound of the margin effect. Wider intervals make a model more cautious; too narrow (coverage below 95%) makes it over-confident.", H.violet);
}
// ---- stage 3
{
  const s = content("Stage 3: evaluation on the randomized holdout", "Every model ranks customers by net-margin effect. On randomized data the Qini curve shows how much margin you gain by treating the top-ranked fraction first.");
  flow(s, [["Score RCT test", `n = ${D.n_test.toLocaleString()}\nτ_margin = τ_R(M−C) − P0·C`], ["Rank and curves", "Qini · AUUC\nuplift curve"], ["Decile calibration", "predicted vs observed\nper decile"], ["DR-OPE of 4 policies", "value, 95% bootstrap CI\nGPU resampling"]], 0.6, 1.45, 12.1, 1.1, H.orange);
  s.addChart(pres.charts.BAR, [{ name: "Qini coefficient (net margin $)", labels: MODELS, values: MODELS.map((m) => Math.round(M[m].qini)) }],
    chartBase({ x: 0.6, y: 2.75, w: 6.2, h: 3.9, barDir: "col", chartColors: MODELS.map((m) => MCOL[m]), showValue: true, dataLabelPosition: "outEnd", dataLabelFormatCode: "#,##0", valAxisLabelFormatCode: "#,##0", showLegend: false, title: "Qini coefficient on net margin (higher = better ranking)", barGapWidthPct: 50 }));
  const rows = [[hdr("Model"), hdr("Qini 95% CI"), hdr("AUUC $")]].concat(MODELS.map((m) => [cell(m, { bold: true, color: MCOL[m] }), cell(`${Math.round(M[m].qini_ci[0]).toLocaleString()} to ${Math.round(M[m].qini_ci[1]).toLocaleString()}`), cell(Math.round(M[m].auuc).toLocaleString())]));
  table(s, rows, 7.1, 2.85, 5.6, [2.1, 2.3, 1.2], { fontSize: 12, rowH: 0.4 });
  callout(s, 7.1, 5.4, 5.6, 1.25, "Ranking quality is a statistical tie", "All five Qini intervals overlap, so models differ in effect-size calibration, not ordering. AUUC is negative because the average effect of a blanket offer is negative.", H.orange);
}
{
  const s = content("Stage 3: four policies on the same customers", "Paired comparison: pi* minus blanket +8.31, minus churn-risk +0.74, minus naive uplift +0.83; all intervals exclude zero.");
  const names = ["Blanket 20%", "Churn-risk", "Naive uplift", "Margin-aware π*"];
  s.addChart(pres.charts.BAR, [{ name: "Lift", labels: names, values: [P_BL, P_CH, P_NV, P_ST].map((p) => +p.dr_lift_per_customer.toFixed(3)) }],
    chartBase({ x: 0.6, y: 1.4, w: 5.6, h: 3.1, barDir: "col", chartColors: [H.grey, H.gold, H.orange, H.green], showValue: true, dataLabelPosition: "outEnd", dataLabelFormatCode: "$0.00", valAxisLabelFormatCode: "$0", showLegend: false, title: `Net margin lift per customer (${BEST}, DR-OPE)`, barGapWidthPct: 55 }));
  s.addChart(pres.charts.BAR, [{ name: "Cannibalized margin ($k)", labels: names, values: [P_BL, P_CH, P_NV, P_ST].map((p) => +(p.cannibalized_margin / 1000).toFixed(1)) }],
    chartBase({ x: 6.4, y: 1.4, w: 6.3, h: 3.1, barDir: "col", chartColors: [H.grey, H.gold, H.orange, H.green], showValue: true, dataLabelPosition: "outEnd", dataLabelFormatCode: "0.0", valAxisLabelFormatCode: "0", showLegend: false, title: "Margin given to baseline renewers ($ thousand)", barGapWidthPct: 55 }));
  const rows = [[hdr("Policy"), hdr("Treated"), hdr("Lift $/cust"), hdr("95% CI"), hdr("Total on test"), hdr("ROI"), hdr("Oracle $/cust")]].concat([["Blanket 20% discount", P_BL], ["Churn-risk targeting", P_CH], ["Naive uplift (τ_R > 0)", P_NV], ["Margin-aware π*", P_ST]].map(([n, p]) =>
    [cell(n, { bold: true }), cell(pct(p.treat_rate, 1)), cell(sf(p.dr_lift_per_customer, 2)), cell(`${f(p.lift_ci_lo, 2)} to ${f(p.lift_ci_hi, 2)}`), cell(money(p.dr_total_lift)), cell(p.roi.toFixed(2)), cell(sf(p.oracle_lift_per_customer, 2))]));
  table(s, rows, 0.6, 4.7, 12.1, [3.0, 1.2, 1.5, 2.1, 1.9, 1.0, 1.4], { fontSize: 12, rowH: 0.4 });
}
{
  const s = content("Stage 3 examples: calibration at the two ends of the ranking", "Observed uplift per decile comes from the randomized cohort: mean margin of treated minus control within each decile of predicted net lift.");
  const dc = D.deciles;
  s.addChart(pres.charts.BAR, [{ name: "Predicted τ_margin", labels: dc.map((d) => String(d.decile)), values: dc.map((d) => +d.pred_tau.toFixed(2)) }, { name: "Observed RCT uplift", labels: dc.map((d) => String(d.decile)), values: dc.map((d) => +d.obs_uplift.toFixed(2)) }],
    chartBase({ x: 0.6, y: 1.4, w: 7.6, h: 5.2, barDir: "col", chartColors: [H.blue, H.orange], showLegend: true, legendPos: "b", valAxisLabelFormatCode: "$0", title: "Predicted vs observed net-margin lift by decile (1 = highest predicted)", barGapWidthPct: 40, catAxisTitle: "Decile", showCatAxisTitle: true, catAxisTitleColor: H.slate, catAxisTitleFontSize: 11 }));
  const d1 = dc[0], d10 = dc[dc.length - 1];
  callout(s, 8.5, 1.5, 4.2, 2.4, "Example 1: decile 1 (offer)", `n = ${d1.n}. Predicted ${money(d1.pred_tau, 2)}, observed ${money(d1.obs_uplift, 2)} (±${(1.96 * d1.obs_se).toFixed(2)}) per customer. The model's best customers really do pay back.`, H.green);
  callout(s, 8.5, 4.1, 4.2, 2.4, "Example 2: decile 10 (suppress)", `n = ${d10.n}. Predicted ${money(d10.pred_tau, 2)}, observed ${money(d10.obs_uplift, 2)} (±${(1.96 * d10.obs_se).toFixed(2)}). The discount destroys margin exactly where the model says it will.`, H.red);
}
// ---- stage 4
{
  const s = content("Stage 4: guardrails turn estimates into decisions", "Each rule removes a different failure mode. The ghost holdout keeps a small randomized control group running in production.");
  flow(s, [["Quadrant", "τ_R and P0 thresholds"], ["τ_margin > 0", "1,573 pass"], ["LCB > τ_min", "1,180 pass\n(α = 0.05)"], ["Margin floor", "(M−C) ≥ 15%·G\n1,180 pass"], ["Ghost holdout", "5% hash bucket\n60 held out"], ["SEND_OFFER", "1,120 offers\n(16.2%)"]], 0.6, 1.45, 12.1, 1.15, H.green);
  const stg = ["Customers scored", "τ_margin > 0", "+ LCB above threshold", "+ margin floor ok", "+ not ghost holdout (SEND)"];
  s.addChart(pres.charts.BAR, [{ name: "Customers", labels: stg, values: [6934, 1573, 1180, 1180, 1120] }],
    chartBase({ x: 0.6, y: 2.8, w: 6.4, h: 3.9, barDir: "bar", chartColors: [H.deep], showValue: true, dataLabelPosition: "outEnd", dataLabelFormatCode: "#,##0", valAxisLabelFormatCode: "#,##0", showLegend: false, title: "Guardrail funnel on the RCT test cohort", catAxisOrientation: "maxMin", barGapWidthPct: 40 }));
  const rows = [[hdr("Quadrant"), hdr("Customers"), hdr("Offered"), hdr("Mean τ_margin"), hdr("Offer rate")],
    [cell("Persuadable", { bold: true, color: H.green }), cell("1,817"), cell("1,120"), cell("+$3.71"), cell("61.6%")], [cell("Sure Thing", { bold: true, color: "9A7400" }), cell("2,113"), cell("0"), cell("−$19.33"), cell("0.0%")],
    [cell("Lost Cause", { bold: true, color: H.slate }), cell("1,980"), cell("0"), cell("−$1.58"), cell("0.0%")], [cell("Sleeping Dog", { bold: true, color: H.red }), cell("1,024"), cell("0"), cell("−$14.09"), cell("0.0%")]];
  table(s, rows, 7.3, 2.9, 5.4, [1.6, 1.1, 0.9, 1.1, 0.7], { fontSize: 12, rowH: 0.42 });
  callout(s, 7.3, 5.2, 5.4, 1.45, "Result", "Every offer goes to a Persuadable; no Sure Thing, Lost Cause or Sleeping Dog is offered. 38% of Persuadables are held back because their lower bound or margin is not safe.", H.green);
}
{
  const s = content("Stage 4 examples: four full decision traces", "D is the interesting one: its point estimate is positive but the 95% lower bound is below zero, so the guardrail refuses to bet on it.");
  const cards = [
    ["A · Persuadable", "C034199", "SEND_OFFER", H.green, ["P0 0.42, τ_R +0.315", "τ_margin $8.31 (LCB $5.27)", "margin after discount 49% of basket", "reasons: APPROVED"]],
    ["B · Sure Thing", "C002369", "SUPPRESS", H.gold, ["P0 0.96, τ_R −0.011", "τ_margin −$18.89 (LCB −$19.59)", "margin after discount 17%", "SURE_THING_CANNIBALIZATION, NEGATIVE_NET_LIFT, LCB_BELOW_THRESHOLD"]],
    ["C · Sleeping Dog", "C015777", "SUPPRESS", H.red, ["P0 0.43, τ_R −0.100", "τ_margin −$12.27 (LCB −$14.31)", "margin after discount 14%", "SLEEPING_DOG_HARM, NEGATIVE_NET_LIFT, LCB_BELOW_THRESHOLD, MARGIN_FLOOR_BREACH"]],
    ["D · Borderline", "C018055", "SUPPRESS", H.orange, ["P0 0.43, τ_R +0.271", "τ_margin +$1.73 (LCB −$0.74)", "margin after discount 36%", "reason: LCB_BELOW_THRESHOLD only"]]];
  cards.forEach((c, i) => {
    const x = 0.6 + i * 3.06;
    card(s, x, 1.5, 2.9, 5.0, { fill: H.white, line: c[3], shadow: true });
    s.addShape(pres.ShapeType.roundRect, { x: x + 0.15, y: 1.65, w: 2.6, h: 0.5, rectRadius: 0.08, fill: { color: c[3] }, line: { color: c[3], width: 0.5 }, objectName: "decision chip" });
    txt(s, c[2], x + 0.15, 1.65, 2.6, 0.5, { fontSize: 15, bold: true, color: H.white, align: "center", valign: "middle" });
    txt(s, [{ text: c[0], options: { bold: true, fontSize: 16, color: H.deep, breakLine: true } }, { text: "ID " + c[1], options: { fontSize: 11, color: H.slate } }], x + 0.15, 2.3, 2.6, 0.7);
    bullets(s, c[4].map((t, k) => (k === 3 ? { text: t, options: { color: H.slate, fontSize: 12 } } : t)), x + 0.1, 3.1, 2.7, 3.3, { fontSize: 13 });
  });
}
// ---- stage 5
{
  const s = content("Stage 5: offer copy and compliance", "Copy is only generated for approved Persuadables. The regex audit is deterministic and always runs; the LLM reviewer is an extra layer. If the server is offline the template is used.");
  flow(s, [["Approved Persuadable", "1,120 eligible for copy"], ["LLM copywriter", "local Qwen3-VL\n(template fallback)"], ["Regex audit", "every % or points figure\n= approved offer"], ["LLM reviewer", "no extra benefits"], ["Ship or fall back", "non-compliant →\ntemplate"]], 0.6, 1.45, 12.1, 1.15, H.red);
  stat(s, 0.6, 2.9, 3.8, "7 of 7", "Regex audit probe strings correct", "labelled compliant / non-compliant set", H.green);
  stat(s, 4.75, 2.9, 3.8, "1,120", "Candidates for copy", "Persuadables with SEND_OFFER", H.teal);
  stat(s, 8.9, 2.9, 3.8, "0 failures", "when the LLM is offline", "template fallback, pipeline never breaks", H.slate);
  card(s, 0.6, 4.5, 5.9, 2.1, { fill: "E6F4EE", line: H.green });
  txt(s, [{ text: "Example 1: approved copy for A (passes)", options: { bold: true, color: H.green, fontSize: 14, breakLine: true } }, { text: "“Hi! As a Gold member, enjoy 20% off when you renew - on us for your Electronics picks. Offer valid for your next renewal.”", options: { fontSize: 13, breakLine: true } }, { text: "audit passed = True, issues: none", options: { fontSize: 12, color: H.slate } }], 0.75, 4.58, 5.6, 1.95);
  card(s, 6.8, 4.5, 5.9, 2.1, { fill: "FBE9E7", line: H.red });
  txt(s, [{ text: "Example 2: hallucinated copy (rejected)", options: { bold: true, color: H.red, fontSize: 14, breakLine: true } }, { text: "“Hi! Enjoy 30% off all Electronics this week - our biggest discount ever!”", options: { fontSize: 13, breakLine: true } }, { text: "audit passed = False, issue: unauthorized discount depth 30%. The template replaces it.", options: { fontSize: 12, color: H.slate } }], 6.95, 4.58, 5.6, 1.95);
}
// ---- stage 6
{
  const s = content("Stage 6: serving and portfolio impact", "Simulation is model-estimated across all 50,000 customers on GPU tensors. Depths other than 20% use a dose-response assumption (kappa = 0.5) and are not learned.");
  flow(s, [["POST /score/single", "τ_margin, CI, quadrant,\ndecision, copy"], ["POST /score/batch", "KPIs: net margin,\ncannibalization saved"], ["POST /policy/simulate", "depth · LCB · floor · ghost"], ["Portfolio", "50,000 customers\nGPU tensor simulation"]], 0.6, 1.45, 12.1, 1.1, H.slate);
  const cats = ["Blanket", "Churn-risk", "Naive uplift", "Margin-aware π*"];
  s.addChart(pres.charts.BAR, [{ name: "10% discount", labels: cats, values: [-129381, 62749, 77900, 88869] }, { name: "20% discount", labels: cats, values: [-387245, 6598, 8953, 45578] }],
    chartBase({ x: 0.6, y: 2.7, w: 7.4, h: 4.0, barDir: "col", chartColors: [H.teal, H.amber], showLegend: true, legendPos: "b", valAxisLabelFormatCode: "$#,##0", title: "Incremental net margin over 50,000 customers ($)", barGapWidthPct: 45 }));
  callout(s, 8.3, 2.8, 4.4, 1.75, "Example 1: 10% off", "π* treats 22% and nets +$88,869 (ROI 1.02, +7.4% of baseline margin); blanket loses $129,381. Cannibalization saved: $222,035.", H.teal);
  callout(s, 8.3, 4.7, 4.4, 1.75, "Example 2: 20% off", "π* treats 15% and nets +$45,578 (ROI 0.35, +3.8%); blanket loses $387,245. Cannibalization saved: $487,891.", H.amber);
}

// ================================================================= SECTION: model comparison
addSection("Model comparison across the flow");
divider("Model comparison across the flow", "All five models, at every stage that produces a metric: training, ranking, calibration, guardrail outcome and business value.");
{
  const s = content("Scorecard: every model at every stage", "Bold teal marks the best value in each column. Train time and RMSE are lower-is-better; the others higher-is-better, except cannibalized margin where lower is better.");
  const cols = [
    ["Train s", (m) => M[m].train_s, (v) => v.toFixed(0), "min"], ["corr τ_R", (m) => M[m].corr_r, (v) => v.toFixed(3), "max"], ["RMSE τ_R", (m) => M[m].rmse_r, (v) => v.toFixed(3), "min"], ["CI cover", (m) => M[m].cov, (v) => pct(v), "max"],
    ["Qini $", (m) => M[m].qini, (v) => Math.round(v).toLocaleString(), "max"], ["Val π* lift", (m) => M[m].val_lift, (v) => sf(v, 2), "max"], ["Treated", (m) => M[m].treat, (v) => pct(v, 1), null],
    ["Cannib. $", (m) => M[m].cannib, (v) => Math.round(v).toLocaleString(), "min"], ["Test π* lift", (m) => M[m].lift, (v) => sf(v, 2), "max"], ["ROI", (m) => M[m].roi, (v) => v.toFixed(2), "max"]];
  const best = cols.map((c) => (c[3] ? MODELS.map((m) => c[1](m)).reduce((a, b) => (c[3] === "max" ? Math.max(a, b) : Math.min(a, b))) : null));
  const stageRow = [hdr("", { fill: { color: H.white } }), hdr("Stage 2: training", { colspan: 4, align: "center", fill: { color: H.violet } }), hdr("Stage 3: evaluation", { colspan: 2, align: "center", fill: { color: H.orange } }), hdr("Stage 4: guardrails", { colspan: 2, align: "center", fill: { color: H.green } }), hdr("Flow: value", { colspan: 2, align: "center", fill: { color: H.deep } })];
  const rows = [stageRow, [hdr("Model"), ...cols.map((c) => hdr(c[0], { align: "center" }))]];
  MODELS.forEach((m) => rows.push([cell(m + (m === BEST ? " ★" : ""), { bold: true, color: MCOL[m] }), ...cols.map((c, i) => { const v = c[1](m); const isB = best[i] !== null && Math.abs(v - best[i]) < 1e-9; return cell(c[2](v), { align: "center", bold: isB, color: isB ? H.teal : H.ink, fill: isB ? { color: H.pale } : undefined }); })]));
  table(s, rows, 0.6, 1.5, 12.1, [2.2, 0.85, 0.95, 1.0, 0.85, 1.1, 1.1, 0.8, 0.95, 1.1, 0.8].map((w, i) => w), { fontSize: 12, rowH: 0.46 });
  txt(s, "Val π* lift = DR-OPE value of the guardrailed policy on the RCT-validation cohort (the selection criterion); Test π* lift is the untouched RCT test cohort. ★ = selected model.", 0.6, 5.3, 12.1, 0.4, { fontSize: 12, color: H.slate });
  callout(s, 0.6, 5.8, 12.1, 0.95, "Reading the scorecard", "No model wins every column. The forest is fastest and best on test; DragonNet and TARNet recover effects best and keep near-nominal coverage; the meta-learners are cheaper but noisier and under-cover. Selection used validation only.", H.teal);
}
{
  const s = content("Business value by model: validation vs test", "The oracle series uses true effects on the same customers each model chose; it is a ceiling for that treated set, not a rival policy. Differences between the top three models are within sampling noise.");
  s.addChart(pres.charts.BAR, [{ name: "RCT-validation π* lift (selection)", labels: MODELS, values: MODELS.map((m) => +M[m].val_lift.toFixed(3)) }, { name: "RCT-test π* lift (reported)", labels: MODELS, values: MODELS.map((m) => +M[m].lift.toFixed(3)) }, { name: "Oracle on same customers", labels: MODELS, values: MODELS.map((m) => +M[m].oracle.toFixed(3)) }],
    chartBase({ x: 0.6, y: 1.4, w: 7.7, h: 5.2, barDir: "col", chartColors: [H.amber, H.deep, H.grey], showValue: true, dataLabelPosition: "outEnd", dataLabelFormatCode: "0.00", dataLabelFontSize: 10, showLegend: true, legendPos: "b", valAxisLabelFormatCode: "$0.0", title: "Net-margin lift per customer of π* by model", barGapWidthPct: 40 }));
  const rows = [[hdr("Model"), hdr("Treated"), hdr("Test 95% CI")]].concat(MODELS.map((m) => [cell(m, { bold: true, color: MCOL[m] }), cell(pct(M[m].treat, 1)), cell(`${f(M[m].lo, 2)} to ${f(M[m].hi, 2)}`)]));
  table(s, rows, 8.6, 1.5, 4.1, [1.8, 0.9, 1.4], { fontSize: 12, rowH: 0.4 });
  callout(s, 8.6, 4.1, 4.1, 2.5, "Why DragonNet was selected", "It had the highest validation value (0.851 vs 0.804 for the forest). On test the forest is slightly ahead (0.980 vs 0.948) but the intervals overlap heavily; picking it now would be choosing on the test set.", H.blue);
}
{
  const s = content("Uncertainty and calibration by model", "A model that is over-confident (coverage far below 95%) lets unreliable customers through the lower-bound guardrail.");
  s.addChart(pres.charts.BAR, [{ name: "95% CI coverage of true τ_R", labels: MODELS, values: MODELS.map((m) => +M[m].cov.toFixed(2)) }],
    chartBase({ x: 0.6, y: 1.4, w: 5.9, h: 3.5, barDir: "col", chartColors: MODELS.map((m) => MCOL[m]), showValue: true, dataLabelPosition: "outEnd", dataLabelFormatCode: "0%", valAxisLabelFormatCode: "0%", valAxisMaxVal: 1.05, valAxisMinVal: 0, showLegend: false, title: "Interval coverage (target 95%)", barGapWidthPct: 50 }));
  s.addChart(pres.charts.BAR, [{ name: "RMSE of τ_R", labels: MODELS, values: MODELS.map((m) => +M[m].rmse_r.toFixed(3)) }],
    chartBase({ x: 6.8, y: 1.4, w: 5.9, h: 3.5, barDir: "col", chartColors: MODELS.map((m) => MCOL[m]), showValue: true, dataLabelPosition: "outEnd", dataLabelFormatCode: "0.000", valAxisLabelFormatCode: "0.00", showLegend: false, title: "RMSE of effect estimate (lower is better)", barGapWidthPct: 50 }));
  callout(s, 0.6, 5.1, 3.9, 1.6, "Good coverage", "DragonNet 94% and TARNet 95%: ensemble spread behaves like a calibrated interval here (empirically, not by theory).", H.green);
  callout(s, 4.7, 5.1, 3.9, 1.6, "Acceptable", "CausalForestDML 89%: principled asymptotic intervals, slightly narrow in this simulation.", H.orange);
  callout(s, 8.8, 5.1, 3.9, 1.6, "Over-confident", "X- and DR-Learner 82%: bootstrap intervals are optimistic, so their lower bounds should be treated with caution.", H.red);
}
{
  const s = content("Which model for which situation", "A practical decision table. All five share one interface: fit(X, y, t) and predict(X) returning tau, interval and std, so they are interchangeable in the guardrail layer.");
  const rows = [[hdr("If you need…"), hdr("Choose"), hdr("Because")],
    [cell("Best effect sizes and calibrated uncertainty", { bold: true }), cell("DragonNet (selected)", { bold: true, color: H.blue }), cell("r = 0.972, coverage 94%, highest validation value; costs 65 s on GPU")],
    [cell("A simpler neural baseline", { bold: true }), cell("TARNet", { bold: true, color: H.violet }), cell("r = 0.971, coverage 95%; drops propensity head and targeted regularization")],
    [cell("Speed and a classical statistical interval", { bold: true }), cell("CausalForestDML", { bold: true, color: H.red }), cell("12 s, effect_interval CIs, best test lift; verify coverage (89%) on real data")],
    [cell("Quick, interpretable baseline on tabular data", { bold: true }), cell("X-Learner", { bold: true, color: H.orange }), cell("30 s; works with imbalanced arms; noisier effects and under-covers (82%)")],
    [cell("Robustness to nuisance-model error", { bold: true }), cell("DR-Learner", { bold: true, color: H.green }), cell("doubly robust by construction; highest variance here (r = 0.825)")]];
  table(s, rows, 0.6, 1.5, 12.1, [4.0, 2.6, 5.5], { fontSize: 13, rowH: 0.62 });
  callout(s, 0.6, 5.4, 12.1, 1.3, "Disclosure on selection", "The first version selected by validation Qini, which picked the X-Learner by a hair despite worse calibration. After seeing that, the rule was changed to validation DR-OPE value of π*. The test cohort was not used for selection under either rule, but the change was made post hoc.", H.amber);
}

// ================================================================= SECTION: scenarios
addSection("Scenario stories");
divider("Scenario stories", "Six short stories, each told through a screenshot of the Streamlit app: what the person needed, what they did, and what they learned.");
function story(title, persona, did, learned, shot, alt, notes, box) {
  const s = content(title, notes);
  card(s, 0.6, 1.45, 4.5, 5.25, { fill: H.mist });
  txt(s, [{ text: persona, options: { bold: true, fontSize: 14, color: H.deep, breakLine: true } },
    { text: " ", options: { fontSize: 6, breakLine: true } },
    { text: "What they did", options: { bold: true, fontSize: 13, color: H.teal, breakLine: true } }, { text: did, options: { fontSize: 13, breakLine: true } },
    { text: " ", options: { fontSize: 6, breakLine: true } },
    { text: "What they learned", options: { bold: true, fontSize: 13, color: H.teal, breakLine: true } }, { text: learned, options: { fontSize: 13 } }], 0.75, 1.55, 4.2, 5.05);
  pic(s, shot, 5.35, 1.45, 7.35, 5.25, alt);
  return s;
}
story("Scenario 1: Cut the discount from 20% to 10%?", "Maya, VP Lifecycle, must defend the 20% renewal discount at the quarterly review.", "Opens Tab 1 and drags Discount depth from 20% to 10%, keeping margin floor 15%, LCB 95% and ghost holdout 5%.", "At 20% off π* nets +$45.6k while blanket loses $387k. At 10% π* nets +$88.9k (ROI 1.02) and blanket still loses $129k. Savings come from avoided cannibalization: $222k to $488k.", "s1_simulator.png", "Streamlit Tab 1 policy simulator and KPI cards", "Tab 1: Executive KPI and policy simulator.");
story("Scenario 2: Why DragonNet and not the forest?", "Dev, data scientist, is challenged on the model choice.", "Opens Tab 2, overlays the Qini and uplift curves of all five models, then reads the decile calibration and the benchmark table.", "The curves overlap (ranking is a tie). The table shows the differences that matter: calibration and coverage. DragonNet was chosen on validation value, not on test.", "s2_curves.png", "Streamlit Tab 2 Qini and uplift curves", "Tab 2: uplift curves and model benchmarks.");
story("Scenario 3: Who exactly are we suppressing?", "Priya, CRM analyst, audits the suppressed population before approving the policy.", "Opens Tab 3, plots baseline renewal against uplift, colors by quadrant and filters the drill-down to Sure Things and Sleeping Dogs.", "Sure Things sit at high baseline renewal with near-zero uplift (mean −$19.33 each if offered); Sleeping Dogs sit below zero uplift. Together 3,137 of 6,934 test customers are suppressed for good reasons.", "s3_scatter.png", "Streamlit Tab 3 quadrant scatter", "Tab 3: quadrants and guardrail explorer.");
story("Scenario 4: Check three customers before launch", "Sam, campaign manager, wants to see individual decisions.", "Opens Tab 4, selects the Persuadable persona, then Sure Thing and Sleeping Dog; reads the confidence interval, SHAP drivers and decision trace.", "Persuadable: τ_margin +$4.31, LCB +$1.76, SEND_OFFER. The Sure Thing and Sleeping Dog personas are suppressed with named reasons. Margin, elasticity and unsubscribe risk drive the effect.", "s4_inspector.png", "Streamlit Tab 4 customer inspector", "Tab 4: customer inspector and Qwen3-VL studio.");
story("Scenario 5: Is this message allowed to ship?", "Lee, compliance reviewer, worries the LLM will promise a deeper discount.", "Opens the compliance stage of Tab 6: compares an approved message with a hallucinated '30% off' message.", "The deterministic audit rejects any percentage or points figure that differs from the approved offer and swaps in a template. If the LLM server is down, templates are used and nothing fails.", "s6_stage5.png", "Streamlit Tab 6 stage 5 compliance examples", "Tab 6 stage 5.");
story("Scenario 6: From raw data to decision in one view", "Jordan, CFO sponsor, wants the whole story on one page.", "Opens Tab 6: reads the overall header, the guardrail funnel and the three tracked customers.", "16.2% of customers are offered; π* earns +$0.95 per customer against −$7.31 for blanket; each stage below lists its own metrics and two examples so any problem can be traced to a stage.", "s6_overall.png", "Streamlit Tab 6 overall result and funnel", "Tab 6: overall.");

// ================================================================= SECTION: close
addSection("Wrap-up");
{
  const s = content("Limitations and honest caveats", "Be explicit that these are properties of the simulation. The most important caveat for real deployment is that effects at other discount depths are assumed, not learned.");
  const items = [["Synthetic data", "Real data has weaker signal, unobserved confounding and drift. Keep the ghost holdout running in production."], ["One offer, one depth", "Models learn the 20% effect only; other depths use τ_R(d) = τ_R(d0)(d/d0)^0.5, an assumption to validate with a multi-depth test."],
    ["One renewal cycle", "No lifetime-value horizon in M; long-term effects of discounting on price expectations are not modeled."], ["Sampling noise", "n ≈ 6.9k: model-to-model differences are mostly noise; policy-vs-blanket differences are not."],
    ["Heuristic intervals", "Ensemble and bootstrap intervals are empirical; coverage was verified only against synthetic truth (94%, 95%, 89%, 82%, 82%)."], ["Target not reproduced", "The brief hoped for +15 to 25% incremental revenue; this simulation yields +3.8% (20% off) and +7.4% (10% off) of baseline margin, and was not tuned to hit a target."]];
  items.forEach((it, i) => { const x = 0.6 + (i % 2) * 6.15, y = 1.5 + Math.floor(i / 2) * 1.75; callout(s, x, y, 5.95, 1.6, it[0], it[1], i === 5 ? H.red : H.amber); });
}
{
  const s = content("Next steps", "Prioritised by risk reduction: first a real randomized pilot, then multi-depth learning.");
  const rows = [[hdr("#"), hdr("Step"), hdr("Why"), hdr("Success measure")],
    [cell("1", { bold: true }), cell("Run a pilot with a 5% ghost holdout on real data"), cell("Validates the entire chain on real confounding and drift"), cell("Positive DR-OPE lift with CI above zero")],
    [cell("2", { bold: true }), cell("Randomize discount depth (5/10/15/20%) for a month"), cell("Replaces the dose-response assumption with data"), cell("Fitted depth curve per quadrant")],
    [cell("3", { bold: true }), cell("Add multi-arm offers (discount, points, free shipping)"), cell("Different offers suit different Persuadables"), cell("Higher ROI than best single arm")],
    [cell("4", { bold: true }), cell("Trigger scoring from a survival model (S(t) < 0.65)"), cell("Targets customers at the right moment"), cell("Earlier saves at same cost")],
    [cell("5", { bold: true }), cell("Monitor calibration and coverage weekly"), cell("Intervals drift when behaviour changes"), cell("Coverage within 5 points of nominal")]];
  table(s, rows, 0.6, 1.5, 12.1, [0.6, 4.6, 4.0, 2.9], { fontSize: 13, rowH: 0.75 });
}
{
  const s = content("Key takeaways", "Close on the three points the audience should repeat.");
  const t = [["1", "Ask the causal question", "Churn risk is not offer response. Estimating the effect on net margin separates Persuadables from Sure Things and Sleeping Dogs.", H.blue],
    ["2", "Guardrails are the product", "A positive point estimate is not enough: lower bound, margin floor and a ghost holdout make the policy safe to deploy.", H.green],
    ["3", "Evidence on randomized data", `π* earns ${money(P_ST.dr_lift_per_customer, 2)} per customer treating ${pct(P_ST.treat_rate)}; blanket loses ${money(Math.abs(P_BL.dr_lift_per_customer), 2)}. Paired differences exclude zero.`, H.amber]];
  t.forEach((a, i) => { const y = 1.55 + i * 1.7; card(s, 0.6, y, 12.1, 1.5, { fill: H.white, line: a[3], shadow: true });
    s.addShape(pres.ShapeType.ellipse, { x: 0.85, y: y + 0.35, w: 0.8, h: 0.8, fill: { color: a[3] }, line: { color: a[3], width: 0.5 }, objectName: "number badge" });
    txt(s, a[0], 0.85, y + 0.35, 0.8, 0.8, { fontSize: 26, bold: true, color: H.white, align: "center", valign: "middle", fontFace: "Cambria" });
    txt(s, [{ text: a[1], options: { bold: true, fontSize: 18, color: H.deep, breakLine: true } }, { text: a[2], options: { fontSize: 14 } }], 1.95, y + 0.12, 10.5, 1.3, { valign: "middle" }); });
}

// ================================================================= APPENDIX
addSection("Appendix");
divider("Appendix", "A1 Data design · A2 Equations · A3 Configuration · A4 Full metrics · A5 API · A6 Testing and automation · A7 Repository and run · Glossary · Abbreviations");
{
  const s = content("A1 · Data design and splits", "Generator details. Ground truth lives in a separate file and is read only by the benchmark function.");
  const rows = [[hdr("Item"), hdr("Specification")],
    [cell("Population", { bold: true }), cell("50,000 customers; archetype mix 25/35/28/12 (Persuadable / Sure Thing / Lost Cause / Sleeping Dog)")],
    [cell("Assignment", { bold: true }), cell("20% RCT cohort, treatment probability 0.5; 80% observational cohort treated by a historical rule favouring inactive, deal-prone, low-engagement customers (propensity clipped to 0.07 to 0.93)")],
    [cell("Outcome", { bold: true }), cell("R ~ Bernoulli(P0 + T·τ_R); Y = R·(M − T·C); M = basket × gross margin; C = 20% × basket")],
    [cell("Ground-truth effects", { bold: true }), cell("Persuadable τ_R 0.18 to 0.35 (P0 0.28 to 0.55); Sure Thing P0 0.82 to 0.96, τ_R about 0; Lost Cause P0 0.08 to 0.34, τ_R about 0; Sleeping Dog τ_R −0.15 to −0.05")],
    [cell("Raw logs", { bold: true }), cell("orders, revenue, COGS, discounted orders, units, returns, purchase intervals, promo response, recency, emails sent/opened, unsubscribe visits, complaints, loyalty points")],
    [cell("Splits", { bold: true }), cell("obs_train 34,081 · obs_val 6,014 · rct_val 2,971 · rct_test 6,934")],
    [cell("Leakage control", { bold: true }), cell("archetype, p0_true, tau_*_true live in ground_truth.parquet; a test asserts they never appear in features or in the fitting code")]];
  table(s, rows, 0.6, 1.5, 12.1, [2.4, 9.7], { fontSize: 12, rowH: 0.62 });
}
{
  const s = content("A2 · Equations", "Plain-text form of the equations; LaTeX versions are in the README and served by /api/v1/methodology.");
  const eq = [["CATE on net margin", "τ_margin(x) = E[ Y(1) − Y(0) | X = x ]"], ["Expected net lift", "ENL(x) = τ_R·M − (P0 + τ_R)·C  =  τ_R·(M − C) − P0·C"],
    ["DragonNet objective", "L(θ,ε) = mean[ ℓ_out(y, Q) + α·BCE(t, g) + β·ℓ_treg( y, Q + ε·( t/g − (1−t)/(1−g) ) ) ]"], ["DML orthogonalization", "Ỹ = Y − m(X),  T̃ = T − e(X);  τ(x) = argmin Σ α_i(x)·( Ỹ_i − τ·T̃_i )²"],
    ["DR-OPE value", "V(π) = mean[ μ_π(x) + 1(T = π(x)) / P(T = π(x) | x) · ( Y − μ_T(x) ) ]"], ["Activation rule", "π*(x) = 1[ τ_margin > 0  AND  LCB_(1−α) > τ_min  AND  (M − C) ≥ γ·G ]"],
    ["Margin LCB", "LCB = τ_margin − z_(1−α) · |M − C| · σ(τ_R)"], ["Dose-response (assumption)", "τ_R(d) = τ_R(d0) · (d / d0)^κ,  κ = 0.5"]];
  const rows = [[hdr("Name"), hdr("Equation")]].concat(eq.map((e) => [cell(e[0], { bold: true }), cell(e[1], { fontFace: "Cambria" })]));
  table(s, rows, 0.6, 1.5, 12.1, [3.0, 9.1], { fontSize: 13, rowH: 0.56 });
}
{
  const s = content("A3 · Configuration and thresholds", "All values live in configs/config.yaml and are overridable per API request where relevant.");
  const left = [[hdr("Guardrail"), hdr("Default")], [cell("LCB alpha (one-sided)"), cell("0.05")], [cell("Minimum LCB τ_min"), cell("$0.00")], [cell("Margin floor γ"), cell("15% of basket")], [cell("Ghost holdout"), cell("5% (SHA-256 hash)")], [cell("Persuadable τ_R ≥"), cell("0.08")], [cell("Sleeping Dog τ_R ≤"), cell("−0.03")], [cell("Sure Thing P0 ≥"), cell("0.65")], [cell("Propensity clip"), cell("[0.05, 0.95]")], [cell("Discount tiers"), cell("5, 10, 15, 20, 25, 30%")]];
  const right = [[hdr("Model setting"), hdr("Default")], [cell("DragonNet"), cell("hidden 128, 3 layers, dropout 0.15, α = β = 1")], [cell("Training"), cell("AdamW lr 0.002, cosine, 60 epochs, patience 10")], [cell("Ensemble / MC"), cell("5 members × 10 passes")], [cell("XGBoost"), cell("300 trees, depth 4, lr 0.05, hist, CUDA")], [cell("Meta-learner bootstrap"), cell("8 refits")], [cell("Causal forest"), cell("400 trees, leaf 40, depth 12, cv 3")], [cell("Seed"), cell("42")], [cell("Churn policy"), cell("treat if P(renew | no offer) ≤ 0.50")], [cell("LLM"), cell("temperature 0.4, max 220 tokens")]];
  table(s, left, 0.6, 1.5, 5.6, [3.0, 2.6], { fontSize: 12, rowH: 0.46 });
  table(s, right, 6.5, 1.5, 6.2, [2.2, 4.0], { fontSize: 12, rowH: 0.46 });
}
{
  const s = content("A4 · Full metrics per model (RCT test cohort)", "Everything stored in outputs/metrics/model_comparison.json for the five models.");
  const hd = ["Metric", ...MODELS];
  const r = (n, g, fm) => [cell(n, { bold: true }), ...MODELS.map((m) => cell(fm(g(m)), { align: "center" }))];
  const rows = [hd.map((t, i) => hdr(t, i ? { align: "center", fill: { color: MCOL[t] } } : {})),
    r("Train time (s)", (m) => M[m].train_s, (v) => v.toFixed(1)), r("corr(τ̂_R, truth)", (m) => M[m].corr_r, (v) => v.toFixed(3)), r("RMSE τ_R", (m) => M[m].rmse_r, (v) => v.toFixed(3)), r("corr(τ̂_margin, truth)", (m) => M[m].corr_m, (v) => v.toFixed(3)),
    r("95% CI coverage", (m) => M[m].cov, (v) => pct(v)), r("Qini (net margin $)", (m) => M[m].qini, (v) => Math.round(v).toLocaleString()), r("AUUC (net margin $)", (m) => M[m].auuc, (v) => Math.round(v).toLocaleString()),
    r("Qini renewal", (m) => M[m].qini_r, (v) => Math.round(v).toLocaleString()), r("π* lift, validation", (m) => M[m].val_lift, (v) => sf(v, 3)), r("π* lift, test", (m) => M[m].lift, (v) => sf(v, 3)),
    r("π* treat rate", (m) => M[m].treat, (v) => pct(v, 1)), r("π* ROI", (m) => M[m].roi, (v) => v.toFixed(3)), r("π* expected spend $", (m) => M[m].spend, (v) => Math.round(v).toLocaleString()), r("π* total lift $", (m) => M[m].total, (v) => Math.round(v).toLocaleString())];
  table(s, rows, 0.6, 1.45, 12.1, [2.9, 1.84, 1.84, 1.84, 1.84, 1.84], { fontSize: 11, rowH: 0.36 });
}
{
  const s = content("A5 · API reference", "Swagger UI at /apidocs. Errors are JSON with a machine-readable error code; validation returns 400.");
  const rows = [[hdr("Endpoint"), hdr("Input"), hdr("Output")],
    [cell("GET /health", { bold: true }), cell("-"), cell("GPU name and memory, loaded model metadata, local Qwen3-VL connectivity")],
    [cell("GET /api/v1/methodology", { bold: true }), cell("-"), cell("LaTeX formulas, assumptions, quadrant rules, active guardrail thresholds")],
    [cell("POST /api/v1/score/single", { bold: true }), cell("10 features, discount, optional LCB / floor / ghost, generate_copy"), cell("τ_margin, 95% CI, LCB, quadrant, guardrail flags, reasons, action, optional audited copy")],
    [cell("POST /api/v1/score/batch", { bold: true }), cell("customers[], discount"), cell("decisions[] and KPIs: incremental net margin, cannibalization saved, suppression breakdown")],
    [cell("POST /api/v1/policy/simulate", { bold: true }), cell("discount, lcb_alpha, margin_floor, ghost_holdout_pct"), cell("4 policies: treat rate, net margin, ROI, cannibalization; gains vs blanket and churn-only")],
    [cell("POST /api/v1/llm/audit-banner", { bold: true }), cell("image_base64, offer"), cell("Qwen3-VL banner audit; passed = null if the LLM is offline")]];
  table(s, rows, 0.6, 1.5, 12.1, [3.3, 4.0, 4.8], { fontSize: 12, rowH: 0.7 });
}
{
  const s = content("A6 · Testing and automation", "The suite doubles as executable documentation of the guarantees.");
  bullets(s, [{ text: "20 pytest checks, about 18 s; they also pass with CUDA hidden", options: { bold: true } }, "Data: archetype mix, τ ranges, confounded observational vs randomized RCT, no ground-truth leakage", "Math: ENL equals margin CATE, Qini and DR-OPE on a known effect", "Models: DragonNet CUDA forward/backward and CATE recovery; trained models recover effects and beat random; π* beats blanket and naive",
    "Guardrails: truth table, margin-floor monotonicity, ghost holdout determinism, rate and audit log", "LLM: compliance regex blocks hallucinated offers; offline fallback", "API: health, methodology, single, batch, simulate, validation errors, Swagger spec"], 0.6, 1.5, 6.3, 5.2, { fontSize: 14 });
  card(s, 7.2, 1.5, 5.5, 5.2, { fill: H.mist });
  txt(s, [{ text: "run_e2e.sh (8 steps)", options: { bold: true, color: H.deep, fontSize: 15, breakLine: true } },
    ...runs("1 verify Python and CUDA\n2 generate data\n3 engineer features and plots\n4 train and benchmark all models\n5 evaluation plots (300 DPI)\n6 pytest\n7 launch Flask API and Streamlit UI\n8 Playwright over all 6 tabs, full-height screenshots, then shut down only the processes it started", { fontSize: 14 }).map((r) => ({ ...r, options: { ...r.options, breakLine: true } })),
    { text: " ", options: { fontSize: 6, breakLine: true } }, { text: "About 5.5 minutes on an RTX 3090 (FAST=1 for a smoke run).", options: { fontSize: 13, color: H.slate } }], 7.4, 1.65, 5.1, 4.9);
}
{
  const s = content("A7 · Repository layout and how to run", "Setup details are in README section 4.");
  const rows = [[hdr("Path"), hdr("Purpose")],
    [cell("src/data/", { bold: true }), cell("synthetic_generator, feature_engineering")], [cell("src/models/", { bold: true }), cell("dragonnet_cuda, meta_learners_gpu, trainer")], [cell("src/evaluation/", { bold: true }), cell("uplift_metrics (Qini, AUUC, deciles, IPS, DR-OPE), visualizer")],
    [cell("src/policy/", { bold: true }), cell("guardrails, llm_copywriter, service (shared by API and UI)")], [cell("src/api/ · src/ui/", { bold: true }), cell("Flask + Swagger; Streamlit 6 tabs and flow_tab")], [cell("tests/ · configs/", { bold: true }), cell("pytest and Playwright; config.yaml")],
    [cell("outputs/", { bold: true }), cell("data, models, metrics, plots, feature_viz, screenshots, logs")]];
  table(s, rows, 0.6, 1.5, 6.9, [2.3, 4.6], { fontSize: 12, rowH: 0.55 });
  card(s, 7.8, 1.5, 4.9, 4.4, { fill: "1B2430" });
  txt(s, "conda create -n causal-gpu python=3.12\npip install torch --index-url \\\n  https://download.pytorch.org/whl/cu132\npip install -r requirements.txt\npython -m playwright install chromium\ncp .env.example .env\n\n./run_e2e.sh\n\n# Swagger  http://127.0.0.1:5055/apidocs\n# UI       http://127.0.0.1:8611", 8.0, 1.65, 4.6, 4.1, { fontFace: "Courier New", fontSize: 12, color: "DCEFEF" });
  txt(s, "Local LLM: set LOCAL_LLM_BASE_URL (default http://127.0.0.1:1234/v1) and LOCAL_LLM_MODEL=qwen3-vl-30b-a3b-instruct in .env.", 7.8, 6.05, 4.9, 0.7, { fontSize: 12, color: H.slate });
}

// ---------------------------------------------------------------- glossary
function glossary(title, intro, entries, notes) {
  const s = content(title, notes);
  const rows = [[hdr("Term"), hdr("Abbr."), hdr("Meaning"), hdr("High-level definition (why it matters here)")]].concat(entries.map((e) => [cell(e[0], { bold: true, color: H.deep }), cell(e[1] || "-", { align: "center" }), cell(e[2]), cell(e[3])]));
  table(s, rows, 0.6, 1.4, 12.1, [2.1, 0.8, 3.6, 5.6], { fontSize: 10.5, rowH: 0.5 });
  return s;
}
glossary("Glossary 1 · Business and economics", "", [
  ["Retention offer", "", "An incentive (discount or bonus points) sent to encourage renewal", "The treatment we decide on per customer; it costs margin, so it must earn its keep."],
  ["Renewal", "R", "Customer renews at the end of the cycle (1) or not (0)", "The behaviour the offer tries to influence; baseline renewal is P0."],
  ["Gross margin per renewal", "M", "Basket revenue × gross margin % before any incentive", "What a retained customer is worth for one cycle."],
  ["Gross basket revenue", "G", "Average revenue per renewal basket", "Base for the incentive cost and for the margin-floor test."],
  ["Incentive cost", "C", "Discount depth × G, paid by every redeemer", "The cost that makes blanket discounts unprofitable."],
  ["Net contribution margin", "Y", "R × (M − T × C): margin kept after paying the incentive", "The outcome we optimize, not renewal rate alone."],
  ["Cannibalization", "", "Discount paid to customers who would have renewed anyway", "The core leak: most blanket-discount spend is cannibalization."],
  ["Margin floor", "γ", "Minimum share of basket revenue that must remain after the discount (15%)", "Stops offers that are profitable on average but leave too little margin."],
  ["Return on investment", "ROI", "Incremental net margin ÷ expected incentive spend", "Compares policies by efficiency, not just size."],
  ["Blanket discount", "", "Offer the same discount to every customer", "The baseline practice the project replaces."]], "Business terms.");
glossary("Glossary 2 · Customer segments and policies", "", [
  ["Persuadable", "", "Renews because of the offer (τ_R ≥ 0.08)", "The only segment where an offer can create value."],
  ["Sure Thing", "", "Would renew anyway (high baseline, τ_R ≈ 0)", "Offering to them is pure cannibalization; suppress."],
  ["Lost Cause", "", "Will not renew whatever we do (low baseline, τ_R ≈ 0)", "Offer money is wasted; look for other actions."],
  ["Sleeping Dog", "", "Offer reduces renewal (τ_R ≤ −0.03)", "Contact itself causes unsubscribes; never offer."],
  ["Churn-risk targeting", "", "Offer to customers with high predicted churn", "Common alternative; mixes Persuadables with Lost Causes and Dogs."],
  ["Naive uplift", "", "Offer whenever the estimated renewal effect is positive", "Ignores cost and uncertainty; can still lose money."],
  ["Margin-aware policy", "π*", "Offer only if effect > 0, LCB above threshold, margin floor met", "The deployed decision rule."],
  ["Ghost holdout", "", "5% of otherwise eligible customers deterministically withheld (SHA-256 hash)", "Keeps a randomized control running to monitor the model; audited in a log."],
  ["Quadrant", "", "Segment label from τ_R and P0 thresholds", "Explains each decision; the send/suppress rule is π*, not the label."],
  ["Decision reasons", "", "Machine-readable codes such as LCB_BELOW_THRESHOLD", "Every suppression is explainable and auditable."]], "Segments and policies.");
glossary("Glossary 3 · Causal inference and evaluation", "", [
  ["Conditional average treatment effect", "CATE", "Expected outcome change from treatment for customers with features x", "The core quantity: τ_R for renewal, τ_margin for net margin."],
  ["Uplift", "", "Incremental effect of an action versus not acting", "Another name for the treatment effect; what we rank customers by."],
  ["Randomized controlled trial", "RCT", "Treatment assigned by coin flip", "Gives unbiased evaluation; our test and validation cohorts."],
  ["Confounding", "", "Treatment depends on traits that also affect the outcome", "Why the naive observational comparison shows −25.5% instead of +6.4%."],
  ["Propensity score", "e(x)", "Probability of receiving treatment given features", "Used to reweight; clipped to [0.05, 0.95] for stability."],
  ["Ignorability / Positivity / SUTVA", "", "No hidden confounders; every customer could get either arm; no interference", "The three assumptions that make the effect identifiable."],
  ["Lower confidence bound", "LCB", "Conservative estimate: mean − z × std", "Offers require the bound, not just the mean, to be positive."],
  ["Qini / AUUC", "", "Cumulative gain from treating the top-ranked fraction; area under the uplift curve", "Judge ranking quality on randomized data."],
  ["Decile calibration", "", "Predicted vs observed uplift per decile of predicted effect", "Checks the numbers, not only the order."],
  ["Doubly robust off-policy evaluation", "DR-OPE", "Estimates a policy's value from logged data using outcome models and propensities", "Estimates what a policy would earn; consistent if either model is right."]], "Causal terms.");
glossary("Glossary 4 · Models and engineering", "", [
  ["DragonNet", "", "Neural net with shared trunk, propensity head, two outcome heads and targeted regularization", "Selected model; learns a representation useful for both treatment and outcome."],
  ["TARNet", "", "Treatment-agnostic representation network: shared trunk, two outcome heads", "Simpler neural baseline (DragonNet without propensity/ε)."],
  ["X-Learner", "", "Meta-learner imputing individual effects then blending by propensity", "Strong with imbalanced treatment arms."],
  ["DR-Learner", "", "Regresses a doubly robust pseudo-outcome on features", "Robust to nuisance errors; higher variance."],
  ["Causal Forest DML", "", "Honest forest on residualised outcome and treatment (double machine learning)", "Statistical CIs from effect_interval; fastest here."],
  ["Nuisance model", "", "Helper models for baseline renewal, outcome and propensity", "Not the target, but errors here can bias the effect; we cross-fit them."],
  ["Cross-fitting", "", "Predict each fold with models trained on the other folds", "Avoids overfitting bias in DML and DR learners."],
  ["Ensemble + MC-dropout", "", "Many networks and random dropout masks give a spread of predictions", "Source of DragonNet's uncertainty and LCB."],
  ["Mixed precision (bf16)", "AMP", "Run math in 16-bit on GPU with 32-bit losses", "Speeds training on CUDA; losses stay in float32 for stability."],
  ["Dose-response assumption", "κ", "Assumed scaling of effect with discount depth: (d/d0)^0.5", "An assumption for off-20% depths; replace with experimental data."]], "Model and engineering terms.");
{
  const s = content("Abbreviations", "Symbols and acronyms used across the deck and the README.");
  const ab = [["AMP", "Automatic mixed precision"], ["API", "Application programming interface"], ["AUUC", "Area under the uplift curve"], ["BCE", "Binary cross-entropy"], ["CATE", "Conditional average treatment effect"], ["CI", "Confidence interval"], ["CUDA", "NVIDIA GPU compute platform"], ["DML", "Double machine learning"],
    ["DR", "Doubly robust"], ["DR-OPE", "Doubly robust off-policy evaluation"], ["ENL", "Expected net lift"], ["GPU", "Graphics processing unit"], ["IPS", "Inverse propensity scoring"], ["KPI", "Key performance indicator"], ["LCB", "Lower confidence bound"], ["LLM / VLM", "Large language / vision-language model"],
    ["MC", "Monte Carlo (dropout)"], ["OPE", "Off-policy evaluation"], ["P0", "P(renew | no offer), baseline renewal"], ["RCT", "Randomized controlled trial"], ["RMSE", "Root mean squared error"], ["ROI", "Return on investment"], ["SHAP", "Shapley additive explanations"], ["SMD", "Standardized mean difference"],
    ["SUTVA", "Stable unit treatment value assumption"], ["T / R / Y", "Treatment / renewal / net margin outcome"], ["M / G / C", "Margin / gross basket revenue / incentive cost"], ["τ_R, τ_margin", "Treatment effect on renewal, on net margin"], ["π*", "Margin-aware activation policy"], ["XGB", "XGBoost gradient-boosted trees"]];
  const half = Math.ceil(ab.length / 2);
  [ab.slice(0, half), ab.slice(half)].forEach((part, i) => {
    const rows = [[hdr("Abbr."), hdr("Meaning")]].concat(part.map((a) => [cell(a[0], { bold: true, color: H.deep }), cell(a[1])]));
    table(s, rows, 0.6 + i * 6.15, 1.4, 5.95, [1.5, 4.45], { fontSize: 11, rowH: 0.34 });
  });
}

// ================================================================= fill the TOC
{
  const s = tocSlide;
  s.addNotes("Section map with slide numbers.");
  const by = Object.fromEntries(sections.map((x) => [x.title, x]));
  const boxes = [
    ["Overview", sections[0].items[0].n, `Slides ${sections[0].items[0].n} to ${sections[0].items[sections[0].items.length - 1].n}`, "Executive summary · business problem · high-level end-to-end flow · documentation map · overall results · flow-level and stage-level metrics map"],
    ["Stage-by-stage flow", by["Stage-by-stage flow"].first, "", "Stage 1 data and features · Stage 2 the five models, metrics, examples · Stage 3 evaluation, policies, deciles · Stage 4 guardrails and traces · Stage 5 copy and compliance · Stage 6 serving and portfolio"],
    ["Model comparison across the flow", by["Model comparison across the flow"].first, "", "Scorecard of all five models at every stage · business value, validation vs test · uncertainty and calibration · which model for which situation"],
    ["Scenario stories", by["Scenario stories"].first, "", "Six stories told with Streamlit screenshots: simulator, benchmarks, quadrant audit, customer inspector, compliance review, one-page view"],
    ["Wrap-up", by["Wrap-up"].first, "", "Limitations and honest caveats · next steps · key takeaways"],
    ["Appendix and glossary", by["Appendix"].first, "", "A1 data design · A2 equations · A3 configuration · A4 full metrics · A5 API · A6 testing · A7 repository · Glossary (4 slides) · Abbreviations"]];
  boxes.forEach((b, k) => {
    const col = k % 2, row = Math.floor(k / 2), x = 0.6 + col * 6.15, y = 1.45 + row * 1.8;
    card(s, x, y, 5.95, 1.65, { fill: H.mist });
    s.addShape(pres.ShapeType.ellipse, { x: x + 0.15, y: y + 0.15, w: 0.5, h: 0.5, fill: { color: H.teal }, line: { color: H.teal, width: 0.5 }, objectName: "section badge" });
    txt(s, String(k + 1), x + 0.15, y + 0.15, 0.5, 0.5, { fontSize: 16, bold: true, color: H.white, align: "center", valign: "middle" });
    txt(s, [{ text: b[0], options: { bold: true, fontSize: 16, color: H.deep, breakLine: true } }, { text: b[2] || `from slide ${b[1]}`, options: { fontSize: 11, color: H.slate } }], x + 0.8, y + 0.1, 5.0, 0.6);
    txt(s, b[3], x + 0.15, y + 0.75, 5.65, 0.85, { fontSize: 12, color: H.ink });
  });
}

// ---------------------------------------------------------------- write
(async () => {
  await pres.writeFile({ fileName: OUT });
  await applyTheme(OUT, THEME);
  console.log("wrote", OUT, "slides:", pres.slides.length);
})();
