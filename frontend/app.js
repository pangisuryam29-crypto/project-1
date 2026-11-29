(() => {
  "use strict";

  const configuredApiBase = window.PHISHING_API_BASE
    || document.querySelector('meta[name="api-base"]')?.content
    || "http://127.0.0.1:8000";
  const API_BASE = configuredApiBase.replace(/\/+$/, "");
  const PAGE_TITLES = {
    dashboard: "Dashboard",
    scanner: "URL Scanner",
    results: "Detection Results",
    quantum: "Quantum ML Lab",
    comparison: "Model Comparison",
    history: "Scan History",
    reports: "Reports",
    about: "About Project",
  };
  const HISTORY_PAGE_SIZE = 20;
  const state = {
    stats: null,
    history: [],
    historyTotal: 0,
    historyOffset: 0,
    historyFilters: { search: "", classification: "", risk_category: "" },
    comparisons: null,
    selectedScan: null,
  };

  const byId = (id) => document.getElementById(id);
  const make = (tag, className, text) => {
    const node = document.createElement(tag);
    if (className) node.className = className;
    if (text !== undefined && text !== null) node.textContent = String(text);
    return node;
  };

  async function api(path, options = {}) {
    let response;
    try {
      response = await fetch(`${API_BASE}${path}`, {
        ...options,
        headers: {
          ...(options.body ? { "Content-Type": "application/json" } : {}),
          ...options.headers,
        },
      });
    } catch (error) {
      throw new Error(`Could not reach the API at ${API_BASE}. Check that FastAPI is running and CORS allows this frontend.`);
    }

    if (!response.ok) {
      let detail = `Request failed with HTTP ${response.status}.`;
      try {
        const body = await response.json();
        if (typeof body.detail === "string") detail = body.detail;
      } catch (error) {
        // Keep the HTTP status when the server does not return JSON.
      }
      const requestError = new Error(detail);
      requestError.status = response.status;
      throw requestError;
    }
    return response;
  }

  async function getJson(path) {
    const response = await api(path);
    return response.json();
  }

  function setApiStatus(status, text) {
    const node = byId("api-status");
    node.dataset.state = status;
    byId("api-status-text").textContent = text;
  }

  function toast(message, isError = false) {
    const node = make("div", `toast${isError ? " error" : ""}`, message);
    byId("toast-region").append(node);
    window.setTimeout(() => node.remove(), 4200);
  }

  function formatDate(value, options = {}) {
    if (!value) return "—";
    const date = new Date(value);
    if (Number.isNaN(date.getTime())) return "—";
    return new Intl.DateTimeFormat(undefined, {
      dateStyle: options.dateStyle || "medium",
      timeStyle: options.timeStyle || "short",
    }).format(date);
  }

  function number(value) {
    return Number.isFinite(Number(value)) ? Number(value).toLocaleString() : "—";
  }

  function setText(id, value) {
    byId(id).textContent = value === null || value === undefined ? "—" : String(value);
  }

  function classificationPill(value) {
    const name = value || "unavailable";
    const node = make("span", `classification-pill class-${name}`);
    node.textContent = name;
    return node;
  }

  function riskPill(value) {
    const name = value || "unknown";
    const node = make("span", `risk-pill risk-${name}`, name);
    return node;
  }

  function showPage(page) {
    if (!PAGE_TITLES[page]) return;
    document.querySelectorAll("[data-view]").forEach((section) => {
      section.classList.toggle("is-visible", section.dataset.view === page);
    });
    document.querySelectorAll("[data-page]").forEach((link) => {
      const active = link.dataset.page === page;
      link.classList.toggle("is-active", active);
      if (active) link.setAttribute("aria-current", "page");
      else link.removeAttribute("aria-current");
    });
    byId("page-title").textContent = PAGE_TITLES[page];
    byId("sidebar").classList.remove("is-open");
    window.location.hash = page;
  }

  function useCurrentHash() {
    const page = window.location.hash.replace(/^#/, "");
    showPage(PAGE_TITLES[page] ? page : "dashboard");
  }

  function renderTrend(scans) {
    const host = byId("trend-chart");
    host.replaceChildren();
    if (!scans.length) {
      host.append(make("div", "chart-empty", "No saved scans yet. Run a URL scan to build the trend."));
      return;
    }

    const daily = new Map();
    for (const scan of scans) {
      const day = String(scan.scan_timestamp || "").slice(0, 10);
      if (day) daily.set(day, (daily.get(day) || 0) + 1);
    }
    const series = [...daily.entries()].sort(([a], [b]) => a.localeCompare(b)).slice(-10);
    const width = 720;
    const height = 220;
    const left = 38;
    const right = 18;
    const top = 14;
    const bottom = 35;
    const plotWidth = width - left - right;
    const plotHeight = height - top - bottom;
    const max = Math.max(1, ...series.map((item) => item[1]));
    const svg = document.createElementNS("http://www.w3.org/2000/svg", "svg");
    svg.setAttribute("viewBox", `0 0 ${width} ${height}`);
    svg.setAttribute("class", "chart-svg");
    svg.setAttribute("role", "img");
    svg.setAttribute("aria-label", "Saved scan count per day from recent history");

    for (let step = 0; step <= 3; step += 1) {
      const y = top + (plotHeight * step) / 3;
      const line = svgNode("line", { x1: left, y1: y, x2: width - right, y2: y, class: "grid-line" });
      svg.append(line);
      const label = svgNode("text", { x: left - 8, y: y + 3, "text-anchor": "end" });
      label.textContent = String(Math.ceil(max * (1 - step / 3)));
      svg.append(label);
    }
    const points = series.map(([day, count], index) => {
      const x = series.length === 1 ? left + plotWidth / 2 : left + (plotWidth * index) / (series.length - 1);
      const y = top + plotHeight - (count / max) * plotHeight;
      return { x, y, day, count };
    });
    const linePath = points.map((point, index) => `${index ? "L" : "M"}${point.x},${point.y}`).join(" ");
    const areaPath = `${linePath} L${points[points.length - 1].x},${top + plotHeight} L${points[0].x},${top + plotHeight} Z`;
    const defs = svgNode("defs");
    const gradient = svgNode("linearGradient", { id: "trend-fill", x1: "0", x2: "0", y1: "0", y2: "1" });
    gradient.append(svgNode("stop", { offset: "0%", "stop-color": "#45d9ed", "stop-opacity": ".22" }));
    gradient.append(svgNode("stop", { offset: "100%", "stop-color": "#45d9ed", "stop-opacity": "0" }));
    defs.append(gradient);
    svg.append(defs);
    svg.append(svgNode("path", { d: areaPath, class: "trend-area" }));
    svg.append(svgNode("path", { d: linePath, class: "trend-line" }));
    points.forEach((point, index) => {
      svg.append(svgNode("circle", { cx: point.x, cy: point.y, r: 4, class: "trend-point" }));
      if (index === 0 || index === points.length - 1 || index % 2 === 0) {
        const label = svgNode("text", { x: point.x, y: height - 8, "text-anchor": "middle" });
        label.textContent = point.day.slice(5);
        svg.append(label);
      }
    });
    svg.append(svgNode("line", { x1: left, y1: top + plotHeight, x2: width - right, y2: top + plotHeight, class: "axis-line" }));
    host.append(svg);
  }

  function svgNode(tag, attributes = {}) {
    const node = document.createElementNS("http://www.w3.org/2000/svg", tag);
    Object.entries(attributes).forEach(([name, value]) => node.setAttribute(name, String(value)));
    return node;
  }

  function renderRiskDistribution(stats) {
    const host = byId("risk-distribution");
    host.replaceChildren();
    const categories = [
      ["Low", stats.risk_categories?.low || 0],
      ["Moderate", stats.risk_categories?.moderate || 0],
      ["High", stats.risk_categories?.high || 0],
    ];
    const max = Math.max(1, ...categories.map((entry) => entry[1]));
    categories.forEach(([label, count]) => {
      const item = make("div", "risk-item");
      const head = make("div", "risk-item-head");
      head.append(make("span", "", label), make("strong", "", number(count)));
      const track = make("div", "risk-track");
      const fill = make("span");
      fill.style.width = `${Math.max(count > 0 ? 5 : 0, (count / max) * 100)}%`;
      track.append(fill);
      item.append(head, track);
      host.append(item);
    });
  }

  function fillRecentScans(scans) {
    const body = byId("recent-scans");
    body.replaceChildren();
    if (!scans.length) {
      const row = make("tr");
      row.append(make("td", "table-empty", "No scan history is available yet."));
      row.firstElementChild.colSpan = 5;
      body.append(row);
      return;
    }
    scans.slice(0, 5).forEach((scan) => {
      const row = make("tr");
      row.append(make("td", "url-cell", scan.submitted_url));
      const classification = make("td");
      classification.append(classificationPill(scan.classification));
      const risk = make("td");
      risk.append(riskPill(scan.risk_indicator?.category));
      row.append(classification, risk, make("td", "date-cell", formatDate(scan.scan_timestamp)));
      const action = make("td");
      action.append(detailButton(scan.scan_id));
      row.append(action);
      body.append(row);
    });
  }

  function renderHistoryTable(scans, total) {
    const body = byId("history-table");
    body.replaceChildren();
    if (!scans.length) {
      const row = make("tr");
      row.append(make("td", "table-empty", "No saved scans yet. Scans are stored after a successful prediction."));
      row.firstElementChild.colSpan = 7;
      body.append(row);
    } else {
      scans.forEach((scan) => {
        const row = make("tr");
        row.append(make("td", "id-cell", `#${scan.scan_id}`));
        row.append(make("td", "url-cell", scan.submitted_url));
        const classification = make("td");
        classification.append(classificationPill(scan.classification));
        const risk = make("td");
        risk.append(riskPill(scan.risk_indicator?.category));
        row.append(classification, risk);
        row.append(make("td", "", scan.model_disagreement === null ? "Single model" : scan.model_disagreement ? "Disagreement" : "Agreed"));
        row.append(make("td", "date-cell", formatDate(scan.scan_timestamp)));
        const action = make("td");
        action.append(detailButton(scan.scan_id));
        row.append(action);
        body.append(row);
      });
    }
    const start = total === 0 ? 0 : state.historyOffset + 1;
    const end = Math.min(state.historyOffset + HISTORY_PAGE_SIZE, total);
    setText("history-count", `Showing ${start}–${end} of ${number(total)} scans`);
    byId("history-prev").disabled = state.historyOffset <= 0;
    byId("history-next").disabled = state.historyOffset + HISTORY_PAGE_SIZE >= total;
  }

  function historyRequestPath(offset, filters = state.historyFilters) {
    const parameters = new URLSearchParams({
      limit: String(HISTORY_PAGE_SIZE),
      offset: String(offset),
    });
    Object.entries(filters).forEach(([name, value]) => {
      if (value) parameters.set(name, value);
    });
    return `/api/history?${parameters.toString()}`;
  }

  function detailButton(scanId) {
    const button = make("button", "table-action", "Details");
    button.type = "button";
    button.dataset.scanId = String(scanId);
    button.addEventListener("click", () => loadScanDetail(scanId));
    return button;
  }

  async function loadScanDetail(scanId) {
    try {
      const record = await getJson(`/api/history/${encodeURIComponent(scanId)}`);
      state.selectedScan = record;
      renderResult(record, byId("results-content"));
      renderResultPreview(record);
      showPage("results");
    } catch (error) {
      toast(error.message, true);
    }
  }

  function renderResultPreview(scan) {
    const host = byId("scanner-result-preview");
    host.replaceChildren();
    const row = make("div", "model-result-row");
    const text = make("div");
    text.append(make("strong", "", scan.submitted_url));
    text.append(make("small", "", `Scan #${scan.scan_id} · ${formatDate(scan.scan_timestamp)}`));
    row.append(text, classificationPill(scan.classification));
    host.append(row);
  }

  function renderResult(scan, host) {
    host.replaceChildren();
    const hero = make("article", "panel result-hero");
    const left = make("div", "result-classification");
    const icon = make("span", `result-emblem class-${scan.classification}`);
    icon.textContent = scan.classification === "phishing" ? "!" : scan.classification === "uncertain" ? "?" : "✓";
    const title = make("div");
    title.append(make("div", "eyebrow", `SCAN #${scan.scan_id || "LATEST"} · ${formatDate(scan.scan_timestamp)}`));
    title.append(make("h2", "", scan.classification));
    title.append(make("div", "result-url", scan.submitted_url));
    left.append(icon, title);
    const risk = make("div", "risk-score");
    const score = make("strong", "", scan.risk_indicator?.score ?? "—");
    score.append(make("small", "", "/100"));
    risk.append(score);
    risk.append(make("span", "", `${scan.risk_indicator?.category || "unknown"} rule-based risk`));
    hero.append(left, risk);
    host.append(hero);

    const twoCol = make("div", "result-two-col");
    const modelPanel = make("article", "panel");
    modelPanel.append(make("div", "eyebrow", "MODEL OUTPUTS"), make("h2", "", "Prediction comparison"));
    const modelList = make("div", "model-result-list");
    [["Classical ML", scan.classical_ml_result], ["Quantum ML", scan.quantum_ml_result]].forEach(([label, model]) => {
      const row = make("div", "model-result-row");
      const details = make("div");
      details.append(make("strong", "", label));
      details.append(make("small", "", model?.available ? `${model.model_version} · confidence unavailable` : "Model not trained or unavailable"));
      row.append(details, classificationPill(model?.classification));
      modelList.append(row);
    });
    modelPanel.append(modelList);

    const rulesPanel = make("article", "panel");
    rulesPanel.append(make("div", "eyebrow", "TRANSPARENT RULES"), make("h2", "", "Risk evidence"));
    const rules = make("ul", "rule-list");
    const triggered = scan.risk_indicator?.rules_triggered || [];
    if (!triggered.length) rules.append(make("li", "no-rules", "No configured URL risk rules triggered. This does not establish safety."));
    triggered.forEach((rule) => rules.append(make("li", "", `${rule.description} (+${rule.points})`)));
    rulesPanel.append(rules);
    twoCol.append(modelPanel, rulesPanel);
    host.append(twoCol);

    const featuresPanel = make("article", "panel");
    featuresPanel.append(make("div", "eyebrow", "EXTRACTED URL-ONLY DATA"), make("h2", "", "Relevant features"));
    const featureGrid = make("div", "feature-grid");
    Object.entries(scan.relevant_url_features || {}).forEach(([name, value]) => {
      const chip = make("div", "feature-chip");
      chip.append(make("span", "", name.replaceAll("_", " ")), make("strong", "", value));
      featureGrid.append(chip);
    });
    featuresPanel.append(featureGrid);
    host.append(featuresPanel);

    const explanationPanel = make("article", "panel");
    explanationPanel.append(make("div", "eyebrow", "EXPLANATION"), make("h2", "", "What influenced this result"));
    const copy = make("div", "explanation-copy");
    copy.append(make("p", "", scan.explanation?.summary || "No explanation is available."));
    (scan.explanation?.evidence || []).forEach((evidence) => copy.append(make("p", "", `• ${evidence}`)));
    copy.append(make("p", "", scan.explanation?.limitations || "URL-only analysis; no website visit."));
    explanationPanel.append(copy);
    const importances = scan.explanation?.classical_global_feature_importance || [];
    if (importances.length) {
      explanationPanel.append(make("h3", "", "Global classical feature importance"));
      const max = Math.max(...importances.map((item) => item.importance), 0.0001);
      importances.forEach((item) => {
        const row = make("div", "importance-row");
        row.append(make("span", "", item.feature.replaceAll("_", " ")));
        const track = make("div", "importance-track");
        const fill = make("span");
        fill.style.width = `${(item.importance / max) * 100}%`;
        track.append(fill);
        row.append(track, make("strong", "", item.importance.toFixed(3)));
        explanationPanel.append(row);
      });
    }
    explanationPanel.append(make("p", "panel-note", scan.explanation?.feature_importance_note || ""));
    host.append(explanationPanel);
  }

  function renderModelChart(comparisons) {
    const host = byId("model-chart");
    host.replaceChildren();
    const rows = comparisonRows(comparisons);
    if (!rows.length) {
      host.append(make("div", "chart-empty", "No saved evaluation metrics are available."));
      return;
    }
    const width = Math.max(620, rows.length * 112 + 80);
    const height = 260;
    const left = 38;
    const top = 18;
    const bottom = 48;
    const plotHeight = height - top - bottom;
    const slot = (width - left - 20) / rows.length;
    const svg = svgNode("svg", { viewBox: `0 0 ${width} ${height}`, class: "chart-svg", role: "img", "aria-label": "Measured model accuracy and phishing ROC-AUC comparison" });
    [0, .25, .5, .75, 1].forEach((value) => {
      const y = top + plotHeight * (1 - value);
      svg.append(svgNode("line", { x1: left, y1: y, x2: width - 18, y2: y, class: "grid-line" }));
      const label = svgNode("text", { x: left - 8, y: y + 3, "text-anchor": "end" });
      label.textContent = value.toFixed(2);
      svg.append(label);
    });
    rows.forEach((row, index) => {
      const center = left + slot * index + slot / 2;
      const barWidth = Math.min(20, slot * .24);
      const accuracyHeight = Math.max(0, row.accuracy) * plotHeight;
      const aucHeight = Math.max(0, row.auc) * plotHeight;
      svg.append(svgNode("rect", { x: center - barWidth - 3, y: top + plotHeight - accuracyHeight, width: barWidth, height: accuracyHeight, rx: 4, fill: "#45d9ed", opacity: ".86" }));
      svg.append(svgNode("rect", { x: center + 3, y: top + plotHeight - aucHeight, width: barWidth, height: aucHeight, rx: 4, fill: "#a38bff", opacity: ".9" }));
      const label = svgNode("text", { x: center, y: height - 20, "text-anchor": "middle" });
      label.textContent = row.name.length > 14 ? `${row.name.slice(0, 12)}…` : row.name;
      svg.append(label);
    });
    host.append(svg);
    const legend = make("div", "comparison-legend");
    legend.append(legendItem("Accuracy", ""), legendItem("Phishing ROC-AUC", "roc"));
    host.append(legend);
  }

  function legendItem(label, extraClass) {
    const item = make("span", "legend-item");
    item.append(make("i", `legend-swatch ${extraClass}`), make("span", "", label));
    return item;
  }

  function comparisonRows(comparisons) {
    const classical = comparisons?.classical?.models || [];
    const quantum = comparisons?.quantum?.models || [];
    return [
      ...classical.map((model) => ({
        name: model.model_name || model.model_key,
        accuracy: Number(model.test_accuracy),
        auc: Number(model.test_roc_auc_phishing),
        model,
      })),
      ...quantum.map((model) => ({
        name: model.model_name,
        accuracy: Number(model.test_accuracy),
        auc: Number(model.test_roc_auc_phishing),
        model,
      })),
    ].filter((row) => Number.isFinite(row.accuracy) && Number.isFinite(row.auc));
  }

  function renderComparisonTable(comparisons) {
    const body = byId("comparison-table");
    body.replaceChildren();
    const rows = comparisonRows(comparisons);
    if (!rows.length) {
      const row = make("tr");
      row.append(make("td", "table-empty", "No saved model evaluations are available."));
      row.firstElementChild.colSpan = 6;
      body.append(row);
      return;
    }
    rows.forEach(({ name, model }) => {
      const row = make("tr", name.includes("QSVC") ? "quantum-row" : name.includes("RBF") ? "baseline-row" : "");
      row.append(make("td", "model-name", name));
      ["test_accuracy", "test_precision_phishing", "test_recall_phishing", "test_f1_phishing", "test_roc_auc_phishing"].forEach((key) => {
        const value = Number(model[key]);
        row.append(make("td", "", Number.isFinite(value) ? value.toFixed(4) : "—"));
      });
      body.append(row);
    });
  }

  function renderQuantum(comparisons) {
    const host = byId("quantum-content");
    host.replaceChildren();
    const run = comparisons?.quantum?.run;
    const models = comparisons?.quantum?.models || [];
    const quantum = models.find((model) => String(model.model_name).includes("QSVC"));
    const classical = models.find((model) => String(model.model_name).includes("Classical"));
    if (!run || !quantum) {
      const empty = make("article", "panel empty-state");
      empty.append(make("span", "empty-icon", "⌘"), make("h2", "", "Quantum experiment unavailable"));
      empty.append(make("p", "", "No saved QSVC run was found. Train the quantum experiment to populate this page."));
      host.append(empty);
      return;
    }

    const metrics = make("div", "metric-grid quantum-config-grid");
    [
      ["Qubits", run.qubits],
      ["Sampler shots", run.shots],
      ["Training samples", run.training_records],
      ["Test samples", run.test_records],
    ].forEach(([label, value]) => metrics.append(configTile(label, value)));
    host.append(metrics);

    const detailsGrid = make("div", "quantum-detail-grid");
    const configPanel = make("article", "panel");
    configPanel.append(make("div", "eyebrow", "EXPERIMENT CONFIGURATION"), make("h2", "", "Local ZZ fidelity kernel"));
    const config = make("dl", "config-list");
    const configRows = [
      ["Quantum framework", `${run.versions?.qiskit || "—"} · Qiskit ML ${run.versions?.["qiskit-machine-learning"] || "—"}`],
      ["Feature map", run.feature_map],
      ["Entanglement / repetitions", `${run.feature_map_entanglement} / ${run.feature_map_reps}`],
      ["Simulator", run.simulator],
      ["Random seed", run.random_state],
      ["Input features", (run.feature_names || []).join(", ")],
      ["Requested kernel entries", `${run.kernel_matrix_entries_requested?.training ?? "—"} train · ${run.kernel_matrix_entries_requested?.test ?? "—"} test`],
    ];
    configRows.forEach(([term, value]) => {
      const line = make("div");
      line.append(make("dt", "", term), make("dd", "", value ?? "—"));
      config.append(line);
    });
    configPanel.append(config);

    const performancePanel = make("article", "panel");
    performancePanel.append(make("div", "eyebrow", "OBSERVED METRICS"), make("h2", "", "Same-sample comparison"));
    const table = make("div", "table-wrap");
    const tableElement = make("table");
    const head = make("thead");
    const headRow = make("tr");
    ["Model", "Accuracy", "Phishing ROC-AUC", "Fit", "Predict"].forEach((label) => headRow.append(make("th", "", label)));
    head.append(headRow);
    const body = make("tbody");
    [quantum, classical].filter(Boolean).forEach((model) => {
      const row = make("tr");
      row.append(make("td", "", model.model_name));
      row.append(make("td", "", Number(model.test_accuracy).toFixed(4)));
      row.append(make("td", "", Number(model.test_roc_auc_phishing).toFixed(4)));
      row.append(make("td", "", `${Number(model.fit_seconds).toFixed(3)} s`));
      row.append(make("td", "", `${Number(model.predict_seconds).toFixed(3)} s`));
      body.append(row);
    });
    tableElement.append(head, body);
    table.append(tableElement);
    performancePanel.append(table);
    performancePanel.append(make("p", "panel-note", "Small reproducible experiment; runtime is machine-specific. This comparison does not demonstrate quantum advantage."));
    detailsGrid.append(configPanel, performancePanel);
    host.append(detailsGrid);
  }

  function configTile(label, value) {
    const tile = make("div", "config-tile");
    tile.append(make("span", "", label), make("strong", "", value ?? "—"));
    return tile;
  }

  function renderDashboardStats(stats) {
    state.stats = stats;
    setText("stat-total", number(stats.total_scans));
    setText("stat-phishing", number(stats.phishing_scans));
    setText("stat-legitimate", number(stats.legitimate_scans));
    setText("stat-uncertain", number(stats.uncertain_scans));
    setText("report-total", number(stats.total_scans));
    const hasScans = Number(stats.total_scans) > 0;
    byId("download-csv").disabled = !hasScans;
    byId("download-pdf").disabled = !hasScans;
    renderRiskDistribution(stats);
  }

  function renderAllComparisonViews(comparisons) {
    state.comparisons = comparisons;
    renderModelChart(comparisons);
    renderComparisonTable(comparisons);
    renderQuantum(comparisons);
  }

  async function loadHistoryPage(
    offset = state.historyOffset,
    filters = state.historyFilters,
  ) {
    state.historyFilters = { ...filters };
    const history = await getJson(historyRequestPath(offset, state.historyFilters));
    state.history = history.items || [];
    state.historyTotal = history.total || 0;
    state.historyOffset = history.offset || 0;
    renderHistoryTable(state.history, state.historyTotal);
    return history;
  }

  async function refreshData() {
    setApiStatus("checking", "Refreshing data");
    const results = await Promise.allSettled([
      getJson("/api/health"),
      getJson("/api/dashboard/stats"),
      getJson(historyRequestPath(state.historyOffset)),
      getJson("/api/history?limit=20&offset=0"),
      getJson("/api/models/comparison"),
    ]);

    const [health, stats, history, recentHistory, comparisons] = results;
    if (health.status === "fulfilled") setApiStatus("online", "API connected");
    else setApiStatus("offline", "API unavailable");

    if (stats.status === "fulfilled") renderDashboardStats(stats.value);
    else {
      setText("stat-total", "—");
      setText("stat-phishing", "—");
      setText("stat-legitimate", "—");
      setText("stat-uncertain", "—");
      setText("report-total", "—");
      byId("download-csv").disabled = true;
      byId("download-pdf").disabled = true;
      byId("risk-distribution").replaceChildren(make("div", "chart-empty", stats.reason.message));
    }

    if (history.status === "fulfilled") {
      state.history = history.value.items || [];
      state.historyTotal = history.value.total || 0;
      state.historyOffset = history.value.offset || 0;
      renderHistoryTable(state.history, state.historyTotal);
    } else {
      setText("history-count", `History unavailable: ${history.reason.message}`);
      byId("history-table").replaceChildren();
      const historyErrorRow = make("tr");
      historyErrorRow.append(make("td", "table-empty", history.reason.message));
      historyErrorRow.firstElementChild.colSpan = 7;
      byId("history-table").append(historyErrorRow);
      byId("history-prev").disabled = true;
      byId("history-next").disabled = true;
      toast(history.reason.message, true);
    }

    if (recentHistory.status === "fulfilled") {
      const recentScans = recentHistory.value.items || [];
      fillRecentScans(recentScans);
      renderTrend(recentScans);
      const latest = recentScans[0];
      if (latest) {
        state.selectedScan = latest;
        renderResult(latest, byId("results-content"));
        renderResultPreview(latest);
      } else {
        state.selectedScan = null;
        fillRecentScans([]);
        renderTrend([]);
      }
    } else {
      byId("recent-scans").replaceChildren();
      const recentErrorRow = make("tr");
      recentErrorRow.append(make("td", "table-empty", recentHistory.reason.message));
      recentErrorRow.firstElementChild.colSpan = 5;
      byId("recent-scans").append(recentErrorRow);
      byId("trend-chart").replaceChildren(make("div", "chart-empty", recentHistory.reason.message));
      toast(recentHistory.reason.message, true);
    }

    if (comparisons.status === "fulfilled") renderAllComparisonViews(comparisons.value);
    else {
      renderAllComparisonViews({ classical: { models: [] }, quantum: { models: [] } });
      byId("model-chart").replaceChildren(make("div", "chart-empty", comparisons.reason.message));
      byId("comparison-table").replaceChildren();
      const comparisonErrorRow = make("tr");
      comparisonErrorRow.append(make("td", "table-empty", comparisons.reason.message));
      comparisonErrorRow.firstElementChild.colSpan = 6;
      byId("comparison-table").append(comparisonErrorRow);
      byId("quantum-content").replaceChildren(make("div", "panel chart-empty", comparisons.reason.message));
    }
    if (stats.status === "rejected" || comparisons.status === "rejected") {
      toast("Some dashboard data could not be loaded. Check model artifacts and database status.", true);
    }
  }

  async function submitScan(event) {
    event.preventDefault();
    const input = byId("url-input");
    const button = byId("scan-submit");
    const progress = byId("scan-progress");
    const errorBox = byId("scan-error");
    errorBox.hidden = true;
    button.disabled = true;
    progress.hidden = false;
    try {
      const response = await api("/api/scan", {
        method: "POST",
        body: JSON.stringify({ url: input.value.trim() }),
      });
      const scan = await response.json();
      state.selectedScan = scan;
      renderResult(scan, byId("results-content"));
      renderResultPreview(scan);
      showPage("results");
      toast(`Scan #${scan.scan_id} saved to history.`);
      await refreshData();
    } catch (error) {
      errorBox.textContent = error.message;
      errorBox.hidden = false;
      toast(error.message, true);
    } finally {
      button.disabled = false;
      progress.hidden = true;
    }
  }

  async function downloadReport(path, filename, button) {
    const message = byId("report-message");
    button.disabled = true;
    message.hidden = true;
    try {
      const response = await api(path);
      const blob = await response.blob();
      const url = URL.createObjectURL(blob);
      const link = make("a");
      link.href = url;
      link.download = filename;
      document.body.append(link);
      link.click();
      link.remove();
      window.setTimeout(() => URL.revokeObjectURL(url), 1000);
      message.textContent = `${filename} downloaded from saved scan history.`;
      message.hidden = false;
      message.classList.remove("error");
    } catch (error) {
      message.textContent = error.message;
      message.hidden = false;
      message.classList.add("error");
      toast(error.message, true);
    } finally {
      button.disabled = !state.stats || Number(state.stats.total_scans) === 0;
    }
  }

  function downloadCsv() {
    return downloadReport("/api/reports/csv", "scan-history.csv", byId("download-csv"));
  }

  function downloadPdf() {
    return downloadReport(
      "/api/reports/pdf",
      "scan-history-report.pdf",
      byId("download-pdf"),
    );
  }

  function readHistoryFilters() {
    return {
      search: byId("history-search").value.trim(),
      classification: byId("history-classification").value,
      risk_category: byId("history-risk-category").value,
    };
  }

  function bindEvents() {
    document.querySelectorAll("[data-page]").forEach((link) => {
      link.addEventListener("click", (event) => {
        event.preventDefault();
        showPage(link.dataset.page);
      });
    });
    document.querySelectorAll('[data-action="refresh"]').forEach((button) => {
      button.addEventListener("click", () => refreshData().catch((error) => toast(error.message, true)));
    });
    document.querySelectorAll('[data-action="go-scan"]').forEach((button) => button.addEventListener("click", () => showPage("scanner")));
    document.querySelectorAll('[data-action="go-history"]').forEach((button) => button.addEventListener("click", () => showPage("history")));
    document.querySelectorAll('[data-action="go-results"]').forEach((button) => button.addEventListener("click", () => showPage("results")));
    byId("scan-form").addEventListener("submit", submitScan);
    byId("download-csv").addEventListener("click", downloadCsv);
    byId("download-pdf").addEventListener("click", downloadPdf);
    byId("history-filter-form").addEventListener("submit", async (event) => {
      event.preventDefault();
      try {
        await loadHistoryPage(0, readHistoryFilters());
      } catch (error) {
        toast(error.message, true);
      }
    });
    byId("history-clear-filters").addEventListener("click", async () => {
      byId("history-filter-form").reset();
      try {
        await loadHistoryPage(0, readHistoryFilters());
      } catch (error) {
        toast(error.message, true);
      }
    });
    byId("history-prev").addEventListener("click", async () => {
      try { await loadHistoryPage(Math.max(0, state.historyOffset - HISTORY_PAGE_SIZE)); }
      catch (error) { toast(error.message, true); }
    });
    byId("history-next").addEventListener("click", async () => {
      try { await loadHistoryPage(state.historyOffset + HISTORY_PAGE_SIZE); }
      catch (error) { toast(error.message, true); }
    });
    byId("menu-toggle").addEventListener("click", () => byId("sidebar").classList.toggle("is-open"));
    window.addEventListener("hashchange", useCurrentHash);
  }

  bindEvents();
  useCurrentHash();
  refreshData().catch((error) => {
    setApiStatus("offline", "API unavailable");
    toast(error.message, true);
  });
})();
