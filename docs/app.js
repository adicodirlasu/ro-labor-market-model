/* RO-LaborCast 12–24M Interactive Bilingual Dashboard (RO / EN) */
(function () {
  "use strict";

  function detectInitialLang() {
    try {
      const p = new URLSearchParams(window.location.search).get("lang");
      if (p === "en" || p === "ro") return p;
      const stored = window.localStorage.getItem("ro_laborcast_lang");
      if (stored === "en" || stored === "ro") return stored;
    } catch (_e) {
      // Ignore storage access issues
    }
    return "ro";
  }

  const state = {
    lang: detectInitialLang(),
    data: null,
    scenario: "baseline",
    activeTab: "overview",
    fanTarget: "u_bim_sa",
    compareAll: false,
    bands: { 50: true, 80: true, 95: true },
    simMetric: "u_bim_sa",
    simParams: { mwPct: 0, gdpPp: 0, cpiPp: 0, pubPp: 0 },
    btTarget: "u_bim_sa",
    btHorizon: "12",
    btSample: "full_oos",
    weightsMethod: "Trimmed_InvMSE",
    phillipsX: "vu",
    vifFilter: "all",
    charts: {},
  };

  const TARGET_CONFIG = {
    u_bim_sa: { unit: "%", dec: 2, color: "#2563eb" },
    u_anofm_sa_full: { unit: "%", dec: 2, color: "#0d9488" },
    salariati_yoy_pct: { unit: "%", dec: 2, color: "#7c3aed" },
    w_net_yoy_privat_total_pct: { unit: "%", dec: 2, color: "#2563eb" },
    w_net_yoy_bugetar_pct: { unit: "%", dec: 2, color: "#d97706" },
    w_real_yoy_fisher_pct: { unit: "%", dec: 2, color: "#0d9488" },
  };

  const SCEN_META = {
    baseline: { label: "Baseline", color: "#2563eb", soft: "rgba(37, 99, 235, 0.14)" },
    upside: { label: "Upside", color: "#0d9488", soft: "rgba(13, 148, 136, 0.14)" },
    downside: { label: "Downside", color: "#d97706", soft: "rgba(217, 119, 6, 0.15)" },
  };

  const MODEL_COLORS = [
    "#0d9488", "#2563eb", "#7c3aed", "#d97706", "#dc2626",
    "#0891b2", "#4f46e5", "#65a30d", "#db2777", "#64748b",
  ];

  // i18n helper
  function t(key, vars) {
    const dict = (window.I18N && window.I18N[state.lang]) || (window.I18N && window.I18N.ro) || {};
    let str = dict[key] !== undefined ? dict[key] : key;
    if (vars) {
      Object.entries(vars).forEach(([k, v]) => {
        str = str.replaceAll(`{${k}}`, String(v));
      });
    }
    return str;
  }

  function targetLabel(targetKey) {
    return t(`lbl_t_${targetKey}`);
  }

  function locale() {
    return state.lang === "en" ? "en-US" : "ro-RO";
  }

  function applyStaticTranslations() {
    document.documentElement.lang = state.lang;
    document.title = t("page_title");
    const desc = document.querySelector('meta[name="description"]');
    if (desc) desc.setAttribute("content", t("meta_desc"));

    document.querySelectorAll("[data-i18n]").forEach((el) => {
      el.textContent = t(el.dataset.i18n);
    });
    document.querySelectorAll("[data-i18n-html]").forEach((el) => {
      el.innerHTML = t(el.dataset.i18nHtml);
    });

    // Update dynamic Phillips button text (R2 decimal separator)
    const btnPhilU = document.getElementById("btn-phillips-u");
    if (btnPhilU) {
      btnPhilU.innerHTML = state.lang === "en" ? "u<sub>ILO</sub> (R²=0.474)" : "u<sub>BIM</sub> (R²=0,474)";
    }
    const btnPhilVu = document.querySelector('[data-phillips-x="vu"]');
    if (btnPhilVu) {
      btnPhilVu.textContent = state.lang === "en" ? "V/U (R²=0.778)" : "V/U (R²=0,778)";
    }

    document.querySelectorAll(".lang-btn").forEach((b) => {
      b.classList.toggle("active", b.dataset.lang === state.lang);
    });

    if (state.data) {
      const m = state.data.meta;
      const fs = document.getElementById("fan-subtitle");
      if (fs) {
        fs.textContent = t("fan_subtitle_fmt", {
          m: m.last_actual_month,
          f0: m.forecast_range[0],
          f1: m.forecast_range[1],
        });
      }
    }
  }

  function setLanguage(lang) {
    if (lang !== "ro" && lang !== "en") return;
    state.lang = lang;
    try {
      window.localStorage.setItem("ro_laborcast_lang", lang);
    } catch (_e) {
      // Ignore storage access issues
    }
    applyStaticTranslations();
    if (state.data) {
      hydrateMeta();
      renderActiveTab();
    }
  }

  // Number formatting (locale-aware)
  function fmtNum(v, dec = 2) {
    if (v === null || v === undefined || Number.isNaN(Number(v))) return "—";
    return Number(v).toLocaleString(locale(), {
      minimumFractionDigits: dec,
      maximumFractionDigits: dec,
    });
  }

  function fmtSigned(v, dec = 2, suffix = "") {
    if (v === null || v === undefined || Number.isNaN(Number(v))) return "—";
    const n = Number(v);
    const sign = n > 0 ? "+" : "";
    return `${sign}${fmtNum(n, dec)}${suffix}`;
  }

  function fmtRon(v) {
    if (v === null || v === undefined || Number.isNaN(Number(v))) return "—";
    return `${Math.round(Number(v)).toLocaleString(locale())} RON`;
  }

  function destroyChart(key) {
    if (state.charts[key]) {
      state.charts[key].destroy();
      delete state.charts[key];
    }
  }

  function setChart(key, canvasId, config) {
    const el = document.getElementById(canvasId);
    if (!el || typeof Chart === "undefined") return null;
    destroyChart(key);
    state.charts[key] = new Chart(el.getContext("2d"), config);
    return state.charts[key];
  }

  function tableToObjects(tbl) {
    if (!tbl || !tbl.cols || !tbl.rows) return [];
    const cols = tbl.cols;
    return tbl.rows.map((r) => {
      const o = {};
      for (let i = 0; i < cols.length; i++) o[cols[i]] = r[i];
      return o;
    });
  }

  function translateCoverage(raw) {
    const map = {
      "12M realizat": "cov_12m_real",
      "10M realizat + 2M prognoză": "cov_10m_2m",
      "12M prognoză": "cov_12m_fc",
      "10M prognoză (ian–oct)": "cov_10m_fc",
    };
    return map[raw] ? t(map[raw]) : raw;
  }

  // Vertical cutoff line plugin for forecast origin
  const cutoffPlugin = {
    id: "cutoffLine",
    afterDraw(chart, args, opts) {
      if (!opts || !opts.label) return;
      const idx = chart.data.labels.indexOf(opts.label);
      if (idx < 0) return;
      const xScale = chart.scales.x;
      const yScale = chart.scales.y;
      const x = xScale.getPixelForValue(idx);
      const ctx = chart.ctx;
      ctx.save();
      ctx.beginPath();
      ctx.setLineDash([5, 4]);
      ctx.strokeStyle = opts.color || "#64748b";
      ctx.lineWidth = 1.4;
      ctx.moveTo(x, yScale.top);
      ctx.lineTo(x, yScale.bottom);
      ctx.stroke();
      ctx.setLineDash([]);
      ctx.fillStyle = opts.color || "#475569";
      ctx.font = "600 11px Inter, sans-serif";
      ctx.textAlign = "right";
      ctx.fillText(opts.text || "", x - 6, yScale.top + 14);
      ctx.restore();
    },
  };

  // Horizontal reference line plugin (e.g. RW = 1.00)
  const hLinePlugin = {
    id: "hRefLine",
    afterDraw(chart, args, opts) {
      if (!opts || opts.value === undefined) return;
      const yScale = chart.scales.y;
      const xScale = chart.scales.x;
      const y = yScale.getPixelForValue(opts.value);
      if (y < yScale.top || y > yScale.bottom) return;
      const ctx = chart.ctx;
      ctx.save();
      ctx.beginPath();
      ctx.setLineDash([5, 4]);
      ctx.strokeStyle = opts.color || "#dc2626";
      ctx.lineWidth = 1.5;
      ctx.moveTo(xScale.left, y);
      ctx.lineTo(xScale.right, y);
      ctx.stroke();
      ctx.setLineDash([]);
      ctx.fillStyle = opts.color || "#b91c1c";
      ctx.font = "700 11px Inter, sans-serif";
      ctx.textAlign = "right";
      ctx.fillText(opts.text || "", xScale.right - 6, y - 5);
      ctx.restore();
    },
  };

  function setupChartDefaults() {
    if (typeof Chart === "undefined") return;
    Chart.defaults.font.family = "'Inter', -apple-system, BlinkMacSystemFont, sans-serif";
    Chart.defaults.font.size = 11.5;
    Chart.defaults.color = "#475569";
    Chart.defaults.plugins.legend.labels.usePointStyle = true;
    Chart.defaults.plugins.legend.labels.boxWidth = 9;
    Chart.register(cutoffPlugin, hLinePlugin);
  }

  // ---- DATA FETCH ----
  async function init() {
    applyStaticTranslations();
    try {
      const resp = await fetch("./data/model_data.json");
      if (!resp.ok) throw new Error(`HTTP ${resp.status}`);
      state.data = await resp.json();
      setupChartDefaults();
      applyStaticTranslations();
      hydrateMeta();
      bindEvents();
      renderActiveTab();
      document.getElementById("loading-banner").classList.add("hidden");
    } catch (err) {
      document.getElementById("loading-banner").classList.add("hidden");
      const eb = document.getElementById("error-banner");
      eb.textContent = `${t("error_prefix")}${err.message}`;
      eb.classList.remove("hidden");
    }
  }

  function hydrateMeta() {
    const m = state.data.meta;
    document.getElementById("pill-asof").textContent = t("pill_asof_fmt", { m: m.last_actual_month, ipc: m.last_ipc_month });
    document.getElementById("pill-qa").textContent = t("pill_qa_fmt", { p: m.qa_passed, t: m.qa_total });
    document.getElementById("pill-oos").textContent = t("pill_oos_fmt", {
      n: m.oos_predictions.toLocaleString(locale()),
      f: m.fallbacks,
    });
    const c95 = m.conformal_summary && m.conformal_summary["95"] ? m.conformal_summary["95"].empirical_pct : 95.8;
    document.getElementById("pill-conf").textContent = t("pill_conf_fmt", { v: fmtNum(c95, 1) });
    document.getElementById("footer-drive-link").href = m.drive_links.folder;
  }

  function bindEvents() {
    // Language switcher
    document.querySelectorAll(".lang-btn").forEach((btn) => {
      btn.addEventListener("click", () => setLanguage(btn.dataset.lang));
    });

    // Global scenario segmented control
    document.querySelectorAll(".seg-btn[data-scenario]").forEach((btn) => {
      btn.addEventListener("click", () => {
        state.scenario = btn.dataset.scenario;
        document.querySelectorAll(".seg-btn[data-scenario]").forEach((b) => b.classList.toggle("active", b === btn));
        renderActiveTab();
      });
    });

    // Tabs
    document.querySelectorAll(".tab-btn").forEach((btn) => {
      btn.addEventListener("click", () => {
        const tab = btn.dataset.tab;
        state.activeTab = tab;
        document.querySelectorAll(".tab-btn").forEach((b) => {
          const on = b === btn;
          b.classList.toggle("active", on);
          b.setAttribute("aria-selected", on ? "true" : "false");
        });
        document.querySelectorAll(".tab-panel").forEach((p) => {
          p.classList.toggle("active", p.id === `tab-${tab}`);
        });
        renderActiveTab();
      });
    });

    // Tab 1 controls
    document.getElementById("fan-target").addEventListener("change", (e) => {
      state.fanTarget = e.target.value;
      renderFanChart();
    });
    ["50", "80", "95"].forEach((lvl) => {
      document.getElementById(`band-${lvl}`).addEventListener("change", (e) => {
        state.bands[Number(lvl)] = e.target.checked;
        renderFanChart();
      });
    });
    document.getElementById("compare-all-scen").addEventListener("change", (e) => {
      state.compareAll = e.target.checked;
      renderFanChart();
    });
    document.getElementById("btn-export-csv").addEventListener("click", exportAnnualCsv);

    // Tab 2 simulator sliders & presets
    const slMap = [
      ["sl-mw", "mwPct"],
      ["sl-gdp", "gdpPp"],
      ["sl-cpi", "cpiPp"],
      ["sl-pub", "pubPp"],
    ];
    slMap.forEach(([id, key]) => {
      document.getElementById(id).addEventListener("input", (e) => {
        state.simParams[key] = parseFloat(e.target.value);
        renderSimulator();
      });
    });
    document.querySelectorAll(".preset-btn").forEach((btn) => {
      btn.addEventListener("click", () => applySimPreset(btn.dataset.preset));
    });
    document.querySelectorAll("[data-sim-metric]").forEach((btn) => {
      btn.addEventListener("click", () => {
        state.simMetric = btn.dataset.simMetric;
        document.querySelectorAll("[data-sim-metric]").forEach((b) => b.classList.toggle("active", b === btn));
        renderSimulator();
      });
    });

    // Tab 4 backtest controls
    ["bt-target", "bt-horizon", "bt-sample"].forEach((id) => {
      document.getElementById(id).addEventListener("change", () => {
        state.btTarget = document.getElementById("bt-target").value;
        state.btHorizon = document.getElementById("bt-horizon").value;
        state.btSample = document.getElementById("bt-sample").value;
        renderBacktest();
      });
    });
    document.getElementById("weights-method").addEventListener("change", (e) => {
      state.weightsMethod = e.target.value;
      renderWeightsChart();
    });

    // Tab 5 curves controls
    document.querySelectorAll("[data-phillips-x]").forEach((btn) => {
      btn.addEventListener("click", () => {
        state.phillipsX = btn.dataset.phillipsX;
        document.querySelectorAll("[data-phillips-x]").forEach((b) => b.classList.toggle("active", b === btn));
        renderPhillipsChart();
      });
    });
    document.getElementById("vif-target-filter").addEventListener("change", (e) => {
      state.vifFilter = e.target.value;
      renderVifTable();
    });
  }

  function renderActiveTab() {
    if (!state.data) return;
    if (state.activeTab === "overview") renderOverview();
    else if (state.activeTab === "simulator") renderSimulator();
    else if (state.activeTab === "sectors") renderSectors();
    else if (state.activeTab === "backtest") renderBacktest();
    else if (state.activeTab === "curves") renderCurves();
    else if (state.activeTab === "docs") renderDocs();
  }

  // ---- TAB 1: OVERVIEW ----
  function getAnnualRow(year, scenario) {
    return state.data.annual_summary.find((r) => r.year === year && r.scenario === scenario);
  }

  function renderOverview() {
    const sc = state.scenario;
    const r26 = getAnnualRow(2026, "baseline_est");
    const r27 = getAnnualRow(2027, sc);
    const r28 = getAnnualRow(2028, sc);

    const kpis = [
      {
        cls: "",
        label: t("kpi_u_bim_fmt", { sc: SCEN_META[sc].label }),
        value: `${fmtNum(r27.u_bim_sa_pct, 2)}%`,
        meta: `<span class="badge badge-blue">2028: ${fmtNum(r28.u_bim_sa_pct, 2)}%</span> <span>${t("kpi_vs26")}: ${fmtSigned(r27.u_bim_sa_pct - r26.u_bim_sa_pct, 2, " pp")}</span>`,
      },
      {
        cls: "teal",
        label: t("kpi_net_fmt", { sc: SCEN_META[sc].label }),
        value: fmtRon(r27.w_net_total_ron),
        meta: `<span class="badge badge-teal">2028: ${fmtRon(r28.w_net_total_ron)}</span> <span>${t("kpi_brut28")}: ${fmtRon(r28.w_brut_total_ron)}</span>`,
      },
      {
        cls: r27.w_real_yoy_fisher_pct < 0 ? "amber" : "teal",
        label: t("kpi_real"),
        value: fmtSigned(r27.w_real_yoy_fisher_pct, 2, "%"),
        meta: `<span class="badge ${r28.w_real_yoy_fisher_pct >= 0 ? "badge-teal" : "badge-amber"}">2028: ${fmtSigned(r28.w_real_yoy_fisher_pct, 2, "%")}</span> <span>${t("kpi_ipc28")}: ${fmtNum(r28.ipc_yoy_pct, 2)}%</span>`,
      },
      {
        cls: "purple",
        label: t("kpi_emp"),
        value: `${fmtNum(r27.salariati_mii, 1)} ${t("kpi_unit_k")}`,
        meta: `<span class="badge badge-slate">2028: ${fmtNum(r28.salariati_mii, 1)} ${t("kpi_unit_k")}</span> <span>YoY '28: ${fmtSigned(r28.salariati_yoy_pct, 2, "%")}</span>`,
      },
    ];

    document.getElementById("overview-kpis").innerHTML = kpis
      .map(
        (k) => `
      <div class="kpi-card ${k.cls}">
        <div class="kpi-label">${k.label}</div>
        <div class="kpi-value">${k.value}</div>
        <div class="kpi-meta">${k.meta}</div>
      </div>`
      )
      .join("");

    renderFanChart();
    renderWagesIpcChart();
    renderPrivPubChart();
    renderAnnualTable();
  }

  function renderFanChart() {
    const target = state.fanTarget;
    const tCfg = TARGET_CONFIG[target];
    const tLbl = targetLabel(target);
    const hist = state.data.history_monthly.filter((r) => r.month >= "2022-01");
    const fcActive = state.data.forecasts[state.scenario];
    const labels = [...hist.map((r) => r.month), ...fcActive.map((r) => r.month)];
    const nHist = hist.length;
    const lastHistVal = hist[nHist - 1][target];
    const datasets = [];
    const lowTag = t("chart_band_lo_fmt", { lvl: "" });

    if (!state.compareAll && state.scenario === "baseline") {
      const scColor = SCEN_META.baseline.color;
      const hexToRgba = (hex, a) => {
        const x = hex.replace("#", "");
        const r = parseInt(x.slice(0, 2), 16);
        const g = parseInt(x.slice(2, 4), 16);
        const b = parseInt(x.slice(4, 6), 16);
        return `rgba(${r},${g},${b},${a})`;
      };

      const bandDefs = [
        { lvl: 95, alpha: 0.11 },
        { lvl: 80, alpha: 0.18 },
        { lvl: 50, alpha: 0.28 },
      ];
      bandDefs.forEach(({ lvl, alpha }) => {
        if (!state.bands[lvl]) return;
        const pad = new Array(nHist - 1).fill(null);
        const lo = [...pad, lastHistVal, ...fcActive.map((r) => r[`${target}_lo${lvl}`])];
        const hi = [...pad, lastHistVal, ...fcActive.map((r) => r[`${target}_hi${lvl}`])];
        datasets.push({
          label: t("chart_band_lo_fmt", { lvl }),
          data: lo,
          borderColor: "transparent",
          backgroundColor: "transparent",
          pointRadius: 0,
          tension: 0.2,
          fill: false,
          isBandLo: true,
        });
        datasets.push({
          label: t("chart_band_fmt", { lvl }),
          data: hi,
          borderColor: "transparent",
          backgroundColor: hexToRgba(scColor, alpha),
          pointRadius: 0,
          tension: 0.2,
          fill: "-1",
        });
      });
    } else if (!state.compareAll && state.scenario !== "baseline") {
      const fcBase = state.data.forecasts.baseline;
      const pad = new Array(nHist - 1).fill(null);
      datasets.push({
        label: t("chart_ref_baseline"),
        data: [...pad, lastHistVal, ...fcBase.map((r) => r[target])],
        borderColor: "#94a3b8",
        borderDash: [4, 4],
        borderWidth: 1.7,
        pointRadius: 0,
        tension: 0.2,
      });
    }

    datasets.push({
      label: t("chart_actual"),
      data: [...hist.map((r) => r[target]), ...new Array(fcActive.length).fill(null)],
      borderColor: "#0b1f3a",
      backgroundColor: "#0b1f3a",
      borderWidth: 2.4,
      pointRadius: 0,
      pointHoverRadius: 4,
      tension: 0.18,
    });

    const scenariosToPlot = state.compareAll ? ["baseline", "upside", "downside"] : [state.scenario];
    scenariosToPlot.forEach((sc) => {
      const fc = state.data.forecasts[sc];
      const pad = new Array(nHist - 1).fill(null);
      datasets.push({
        label: t("chart_fc_fmt", { sc: SCEN_META[sc].label }),
        data: [...pad, lastHistVal, ...fc.map((r) => r[target])],
        borderColor: SCEN_META[sc].color,
        backgroundColor: SCEN_META[sc].color,
        borderWidth: 2.5,
        borderDash: [6, 4],
        pointRadius: 0,
        pointHoverRadius: 4.5,
        tension: 0.2,
      });
    });

    setChart("fan", "chart-fan", {
      type: "line",
      data: { labels, datasets },
      options: {
        responsive: true,
        maintainAspectRatio: false,
        interaction: { mode: "index", intersect: false },
        plugins: {
          legend: {
            position: "top",
            labels: {
              filter: (item, chart) => !chart.datasets[item.datasetIndex].isBandLo,
            },
          },
          cutoffLine: {
            label: hist[nHist - 1].month,
            text: t("chart_last_obs_fmt", { m: hist[nHist - 1].month }),
            color: "#64748b",
          },
          tooltip: {
            callbacks: {
              label(ctx) {
                if (ctx.dataset.isBandLo) return null;
                if (ctx.parsed.y === null) return null;
                return ` ${ctx.dataset.label}: ${fmtNum(ctx.parsed.y, tCfg.dec)}${tCfg.unit}`;
              },
            },
          },
        },
        scales: {
          x: {
            grid: { display: false },
            ticks: { maxTicksLimit: 14, maxRotation: 0 },
          },
          y: {
            title: { display: true, text: `${tLbl} (${tCfg.unit})` },
            grid: { color: "#eef2f7" },
          },
        },
      },
    });
    void lowTag;
  }

  function renderWagesIpcChart() {
    const hist = state.data.history_monthly.filter((r) => r.month >= "2023-01");
    const fc = state.data.forecasts[state.scenario];
    const labels = [...hist.map((r) => r.month), ...fc.map((r) => r.month)];

    setChart("wagesIpc", "chart-wages-ipc", {
      type: "line",
      data: {
        labels,
        datasets: [
          {
            label: t("chart_gross_total"),
            data: [...hist.map((r) => r.w_brut_adj2018_total), ...fc.map((r) => r.w_brut_total_ron)],
            borderColor: "#1d4678",
            backgroundColor: "#1d4678",
            borderWidth: 2,
            pointRadius: 0,
            tension: 0.2,
            yAxisID: "y",
          },
          {
            label: t("chart_net_total"),
            data: [...hist.map((r) => r.w_net_spliced_total), ...fc.map((r) => r.w_net_total_ron)],
            borderColor: "#2563eb",
            backgroundColor: "rgba(37,99,235,0.08)",
            borderWidth: 2.3,
            pointRadius: 0,
            fill: true,
            tension: 0.2,
            yAxisID: "y",
          },
          {
            label: t("chart_ipc_yoy"),
            data: [...hist.map((r) => r.ipc_yoy_pct), ...fc.map((r) => r.ipc_yoy_pct)],
            borderColor: "#dc2626",
            borderDash: [5, 3],
            borderWidth: 1.9,
            pointRadius: 0,
            tension: 0.2,
            yAxisID: "y1",
          },
        ],
      },
      options: {
        responsive: true,
        maintainAspectRatio: false,
        interaction: { mode: "index", intersect: false },
        plugins: {
          cutoffLine: { label: state.data.meta.last_actual_month, text: state.data.meta.last_actual_month, color: "#94a3b8" },
        },
        scales: {
          x: { grid: { display: false }, ticks: { maxTicksLimit: 10, maxRotation: 0 } },
          y: {
            position: "left",
            title: { display: true, text: "RON" },
            grid: { color: "#eef2f7" },
          },
          y1: {
            position: "right",
            title: { display: true, text: state.lang === "en" ? "CPI YoY %" : "IPC YoY %" },
            grid: { drawOnChartArea: false },
          },
        },
      },
    });
  }

  function renderPrivPubChart() {
    const hist = state.data.history_monthly.filter((r) => r.month >= "2023-01");
    const fc = state.data.forecasts[state.scenario];
    const labels = [...hist.map((r) => r.month), ...fc.map((r) => r.month)];

    setChart("privPub", "chart-priv-pub", {
      type: "line",
      data: {
        labels,
        datasets: [
          {
            label: t("chart_net_priv_yoy"),
            data: [...hist.map((r) => r.w_net_yoy_privat_total_pct), ...fc.map((r) => r.w_net_yoy_privat_total_pct)],
            borderColor: "#2563eb",
            borderWidth: 2.3,
            pointRadius: 0,
            tension: 0.2,
          },
          {
            label: t("chart_net_pub_yoy"),
            data: [...hist.map((r) => r.w_net_yoy_bugetar_pct), ...fc.map((r) => r.w_net_yoy_bugetar_pct)],
            borderColor: "#d97706",
            borderWidth: 2.2,
            pointRadius: 0,
            tension: 0.2,
          },
          {
            label: t("chart_real_yoy"),
            data: [...hist.map((r) => r.w_real_yoy_fisher_pct), ...fc.map((r) => r.w_real_yoy_fisher_pct)],
            borderColor: "#0d9488",
            borderDash: [5, 3],
            borderWidth: 1.9,
            pointRadius: 0,
            tension: 0.2,
          },
        ],
      },
      options: {
        responsive: true,
        maintainAspectRatio: false,
        interaction: { mode: "index", intersect: false },
        plugins: {
          cutoffLine: { label: state.data.meta.last_actual_month, text: state.data.meta.last_actual_month, color: "#94a3b8" },
          hRefLine: { value: 0, color: "#94a3b8", text: "" },
        },
        scales: {
          x: { grid: { display: false }, ticks: { maxTicksLimit: 10, maxRotation: 0 } },
          y: { title: { display: true, text: "YoY %" }, grid: { color: "#eef2f7" } },
        },
      },
    });
  }

  function renderAnnualTable() {
    const tbody = document.querySelector("#table-annual tbody");
    tbody.innerHTML = state.data.annual_summary
      .map((r) => {
        const hl = r.scenario === state.scenario || (r.year === 2026 && state.scenario === "baseline");
        const scLbl = t(`scen_${r.scenario}`);
        return `<tr class="${hl ? "highlight-row" : ""}">
          <td><strong>${r.year}</strong> · ${scLbl}</td>
          <td>${translateCoverage(r.coverage)}</td>
          <td>${fmtNum(r.u_bim_sa_pct, 2)}%</td>
          <td>${fmtNum(r.u_anofm_sa_pct, 2)}%</td>
          <td>${fmtNum(r.salariati_mii, 1)}</td>
          <td>${fmtSigned(r.salariati_yoy_pct, 2, "%")}</td>
          <td>${fmtNum(r.w_net_total_ron, 0)}</td>
          <td>${fmtNum(r.w_brut_total_ron, 0)}</td>
          <td>${fmtSigned(r.w_net_yoy_privat_pct, 2, "%")}</td>
          <td>${fmtSigned(r.w_net_yoy_bugetar_pct, 2, "%")}</td>
          <td>${fmtSigned(r.w_real_yoy_fisher_pct, 2, "%")}</td>
          <td>${fmtNum(r.ipc_yoy_pct, 2)}%</td>
        </tr>`;
      })
      .join("");
  }

  function exportAnnualCsv() {
    const rows = state.data.annual_summary;
    const cols = Object.keys(rows[0]);
    const csv = [cols.join(","), ...rows.map((r) => cols.map((c) => `"${r[c] ?? ""}"`).join(","))].join("\n");
    const blob = new Blob([csv], { type: "text/csv;charset=utf-8;" });
    const a = document.createElement("a");
    a.href = URL.createObjectURL(blob);
    a.download = state.lang === "en" ? "RO_LaborCast_Annual_Summary_2025_2028.csv" : "RO_LaborCast_Tabel_Anual_2025_2028.csv";
    a.click();
    URL.revokeObjectURL(a.href);
  }

  // ---- TAB 2: INTERACTIVE SIMULATOR ----
  function applySimPreset(preset) {
    const presets = {
      baseline: { mwPct: 0, gdpPp: 0, cpiPp: 0, pubPp: 0 },
      reset: { mwPct: 0, gdpPp: 0, cpiPp: 0, pubPp: 0 },
      upside: { mwPct: 4, gdpPp: 1.2, cpiPp: 0.3, pubPp: 1.6 },
      downside: { mwPct: 0, gdpPp: -1.4, cpiPp: -0.3, pubPp: -1.8 },
      stagflation: { mwPct: 6, gdpPp: -1.2, cpiPp: 2.2, pubPp: -1.0 },
      minwage: { mwPct: 15, gdpPp: 0, cpiPp: 0.4, pubPp: 0 },
    };
    state.simParams = { ...(presets[preset] || presets.baseline) };
    document.getElementById("sl-mw").value = state.simParams.mwPct;
    document.getElementById("sl-gdp").value = state.simParams.gdpPp;
    document.getElementById("sl-cpi").value = state.simParams.cpiPp;
    document.getElementById("sl-pub").value = state.simParams.pubPp;
    renderSimulator();
  }

  function simulatePaths() {
    const { mwPct, gdpPp, cpiPp, pubPp } = state.simParams;
    const baseFc = state.data.forecasts.baseline;
    const sh = state.data.meta.shares;
    const tau = state.data.meta.tau_emp_total;

    const okunBeta = -0.0914;
    const mwUnempBeta = 0.035;

    const pt = {
      itc: { mw: 0.06, cpi: 0.38, gdp: 0.90 },
      constructii: { mw: 0.42, cpi: 0.42, gdp: 1.05 },
      agro_alim: { mw: 0.48, cpi: 0.40, gdp: 0.65 },
      privat_rest: { mw: 0.20, cpi: 0.42, gdp: 0.85 },
      bugetar: { mw: 0.10, cpi: 0.20, gdp: 0.00 },
    };

    return baseFc.map((row, idx) => {
      const h = idx + 1;
      const ramp = Math.min(1, 0.25 + 0.75 * (h / 12));
      const dU = ramp * (okunBeta * gdpPp + mwUnempBeta * mwPct);
      const uBim = Math.max(3.5, row.u_bim_sa + dU);
      const ipc = Math.max(0.5, row.ipc_yoy_pct + cpiPp * ramp);

      const mult = (sec) => {
        const c = pt[sec];
        const extra = sec === "bugetar" ? pubPp : 0;
        const pctShock = ramp * (c.mw * mwPct + c.cpi * cpiPp + c.gdp * gdpPp + extra);
        return 1 + pctShock / 100;
      };

      const wItc = row.w_net_itc_ron * mult("itc");
      const wCon = row.w_net_constructii_ron * mult("constructii");
      const wAgr = row.w_net_agro_alim_ron * mult("agro_alim");
      const wRest = row.w_net_privat_rest_ron * mult("privat_rest");
      const wBug = row.w_net_bugetar_ron * mult("bugetar");

      const wPriv =
        (sh.itc * wItc + sh.constructii * wCon + sh.agro_alim * wAgr + sh.privat_rest * wRest) / sh.privat;
      const wTotal = sh.privat * wPriv + sh.bugetar * wBug;
      const wBrut = wTotal / (1 - tau);

      const nomPctDiff = (wTotal / row.w_net_total_ron - 1) * 100;
      const baseNomYoY = ((1 + row.w_real_yoy_fisher_pct / 100) * (1 + row.ipc_yoy_pct / 100) - 1) * 100;
      const simNomYoY = baseNomYoY + nomPctDiff;
      const wReal = ((1 + simNomYoY / 100) / (1 + ipc / 100) - 1) * 100;

      const directSum = sh.itc * wItc + sh.constructii * wCon + sh.agro_alim * wAgr + sh.privat_rest * wRest + sh.bugetar * wBug;
      const aggErr = Math.abs(wTotal - directSum);

      return {
        month: row.month,
        u_bim_sa: uBim,
        ipc_yoy_pct: ipc,
        w_net_itc_ron: wItc,
        w_net_constructii_ron: wCon,
        w_net_agro_alim_ron: wAgr,
        w_net_privat_rest_ron: wRest,
        w_net_bugetar_ron: wBug,
        w_net_privat_ron: wPriv,
        w_net_total_ron: wTotal,
        w_brut_total_ron: wBrut,
        w_real_yoy_fisher_pct: wReal,
        aggErr,
      };
    });
  }

  function renderSimulator() {
    const { mwPct, gdpPp, cpiPp, pubPp } = state.simParams;
    const mwBase = state.data.meta.min_wage_baseline_ron;
    document.getElementById("val-mw").textContent = fmtSigned(mwPct, 1, "%");
    document.getElementById("sub-mw").textContent = `2027: ${fmtRon(mwBase["2027"] * (1 + mwPct / 100))} · 2028: ${fmtRon(mwBase["2028"] * (1 + mwPct / 100))}`;
    document.getElementById("val-gdp").textContent = fmtSigned(gdpPp, 1, " pp");
    document.getElementById("val-cpi").textContent = fmtSigned(cpiPp, 1, " pp");
    document.getElementById("val-pub").textContent = fmtSigned(pubPp, 1, " pp");

    const baseFc = state.data.forecasts.baseline;
    const simFc = simulatePaths();

    const meanKey = (arr, k) => {
      const sub = arr.filter((r) => r.month.startsWith("2028"));
      return sub.reduce((s, r) => s + r[k], 0) / sub.length;
    };

    const maxAggErr = Math.max(...simFc.map((r) => r.aggErr));
    document.getElementById("sim-identity-check").innerHTML = t("sim_id_check_fmt", { err: maxAggErr.toExponential(1) });

    const bU = meanKey(baseFc, "u_bim_sa");
    const sU = meanKey(simFc, "u_bim_sa");
    const bNet = meanKey(baseFc, "w_net_total_ron");
    const sNet = meanKey(simFc, "w_net_total_ron");
    const bReal = meanKey(baseFc, "w_real_yoy_fisher_pct");
    const sReal = meanKey(simFc, "w_real_yoy_fisher_pct");
    const bBrut = meanKey(baseFc, "w_brut_total_ron");
    const sBrut = meanKey(simFc, "w_brut_total_ron");

    document.getElementById("sim-kpis").innerHTML = `
      <div class="kpi-card">
        <div class="kpi-label">${t("sim_kpi_u")}</div>
        <div class="kpi-value">${fmtNum(sU, 2)}%</div>
        <div class="kpi-meta"><span class="badge ${sU <= bU ? "badge-teal" : "badge-amber"}">Δ ${fmtSigned(sU - bU, 2, " pp")}</span> <span>Base: ${fmtNum(bU, 2)}%</span></div>
      </div>
      <div class="kpi-card teal">
        <div class="kpi-label">${t("sim_kpi_net")}</div>
        <div class="kpi-value">${fmtRon(sNet)}</div>
        <div class="kpi-meta"><span class="badge ${sNet >= bNet ? "badge-blue" : "badge-amber"}">Δ ${fmtSigned(sNet - bNet, 0, " RON")}</span></div>
      </div>
      <div class="kpi-card ${sReal >= 0 ? "teal" : "crimson"}">
        <div class="kpi-label">${t("sim_kpi_real")}</div>
        <div class="kpi-value">${fmtSigned(sReal, 2, "%")}</div>
        <div class="kpi-meta"><span class="badge ${sReal >= bReal ? "badge-teal" : "badge-red"}">Δ ${fmtSigned(sReal - bReal, 2, " pp")}</span> <span>Base: ${fmtSigned(bReal, 2, "%")}</span></div>
      </div>
      <div class="kpi-card purple">
        <div class="kpi-label">${t("sim_kpi_brut")}</div>
        <div class="kpi-value">${fmtRon(sBrut)}</div>
        <div class="kpi-meta"><span class="badge badge-slate">Δ ${fmtSigned(sBrut - bBrut, 0, " RON")}</span></div>
      </div>
    `;

    const labels = baseFc.map((r) => r.month);
    const mKey = state.simMetric;
    const mLbl = mKey === "u_bim_sa" ? t("sim_tog_u") : mKey === "w_real_yoy_fisher_pct" ? t("sim_tog_real") : t("sim_tog_net");
    setChart("simPath", "chart-sim-path", {
      type: "line",
      data: {
        labels,
        datasets: [
          {
            label: "Baseline",
            data: baseFc.map((r) => r[mKey]),
            borderColor: "#64748b",
            borderDash: [5, 4],
            borderWidth: 2,
            pointRadius: 0,
            tension: 0.2,
          },
          {
            label: t("sim_label_sim"),
            data: simFc.map((r) => r[mKey]),
            borderColor: "#2563eb",
            backgroundColor: "rgba(37,99,235,0.12)",
            borderWidth: 2.8,
            fill: "-1",
            pointRadius: 0,
            tension: 0.2,
          },
        ],
      },
      options: {
        responsive: true,
        maintainAspectRatio: false,
        interaction: { mode: "index", intersect: false },
        scales: {
          x: { grid: { display: false }, ticks: { maxTicksLimit: 12 } },
          y: { title: { display: true, text: mLbl }, grid: { color: "#eef2f7" } },
        },
      },
    });

    const secDefs = [
      { key: "w_net_itc_ron", name: t("sec_name_itc") },
      { key: "w_net_privat_rest_ron", name: t("sec_name_privat_rest") },
      { key: "w_net_bugetar_ron", name: t("sec_name_bugetar") },
      { key: "w_net_constructii_ron", name: t("sec_name_constructii") },
      { key: "w_net_agro_alim_ron", name: t("sec_name_agro_alim") },
    ];
    setChart("simSectors", "chart-sim-sectors", {
      type: "bar",
      data: {
        labels: secDefs.map((s) => s.name),
        datasets: [
          {
            label: t("sim_bar_base"),
            data: secDefs.map((s) => Math.round(meanKey(baseFc, s.key))),
            backgroundColor: "#cbd5e1",
            borderRadius: 6,
          },
          {
            label: t("sim_bar_sim"),
            data: secDefs.map((s) => Math.round(meanKey(simFc, s.key))),
            backgroundColor: "#2563eb",
            borderRadius: 6,
          },
        ],
      },
      options: {
        responsive: true,
        maintainAspectRatio: false,
        scales: {
          x: { grid: { display: false } },
          y: { title: { display: true, text: t("sim_yaxis_ron") }, grid: { color: "#eef2f7" } },
        },
      },
    });
  }

  // ---- TAB 3: 5 SECTORS & TAX WEDGE ----
  function renderSectors() {
    const hist = state.data.history_monthly.filter((r) => r.month >= "2021-01");
    const fc = state.data.forecasts[state.scenario];
    const labels = [...hist.map((r) => r.month), ...fc.map((r) => r.month)];

    const secSeries = [
      { label: t("sec_name_itc"), h: "w_net_spliced_itc", f: "w_net_itc_ron", color: "#2563eb" },
      { label: t("sec_name_privat_rest"), h: "w_net_spliced_privat_rest", f: "w_net_privat_rest_ron", color: "#0d9488" },
      { label: t("sec_name_bugetar"), h: "w_net_spliced_bugetar", f: "w_net_bugetar_ron", color: "#d97706" },
      { label: t("sec_name_constructii"), h: "w_net_spliced_constructii", f: "w_net_constructii_ron", color: "#7c3aed" },
      { label: t("sec_name_agro_alim"), h: "w_net_spliced_agro_alim", f: "w_net_agro_alim_ron", color: "#dc2626" },
    ];

    setChart("sectorsLines", "chart-sectors-lines", {
      type: "line",
      data: {
        labels,
        datasets: secSeries.map((s) => ({
          label: s.label,
          data: [...hist.map((r) => r[s.h]), ...fc.map((r) => r[s.f])],
          borderColor: s.color,
          backgroundColor: s.color,
          borderWidth: 2.2,
          pointRadius: 0,
          tension: 0.2,
        })),
      },
      options: {
        responsive: true,
        maintainAspectRatio: false,
        interaction: { mode: "index", intersect: false },
        plugins: {
          cutoffLine: {
            label: state.data.meta.last_actual_month,
            text: t("chart_last_obs_fmt", { m: state.data.meta.last_actual_month }),
            color: "#64748b",
          },
        },
        scales: {
          x: { grid: { display: false }, ticks: { maxTicksLimit: 12 } },
          y: { title: { display: true, text: t("sec_yaxis_net") }, grid: { color: "#eef2f7" } },
        },
      },
    });

    const ptRows = state.data.structural.passthrough_oug156.filter(
      (r) => ["itc", "agro_alim", "constructii"].includes(r.sector)
    );
    const nameMap = {
      itc: t("sec_name_itc"),
      agro_alim: t("sec_name_agro_alim"),
      constructii: t("sec_name_constructii"),
    };
    setChart("passthrough", "chart-passthrough", {
      type: "bar",
      data: {
        labels: ptRows.map((r) => nameMap[r.sector] || r.sector),
        datasets: [
          {
            label: t("sec_pt_label"),
            data: ptRows.map((r) => r.implied_employer_offset_pct),
            backgroundColor: ["#2563eb", "#0d9488", "#d97706"],
            borderRadius: 7,
          },
        ],
      },
      options: {
        responsive: true,
        maintainAspectRatio: false,
        plugins: { legend: { display: false } },
        scales: {
          x: { grid: { display: false } },
          y: { min: 0, max: 110, title: { display: true, text: "Pass-through (%)" }, grid: { color: "#eef2f7" } },
        },
      },
    });

    const sh = state.data.meta.shares;
    const r25 = getAnnualRow(2025, "realizat");
    const r26 = getAnnualRow(2026, "baseline_est");
    const r27 = getAnnualRow(2027, state.scenario);
    const r28 = getAnnualRow(2028, state.scenario);
    const rows = [
      [t("sec_name_itc"), sh.itc, "w_net_itc_ron", false],
      [t("sec_name_privat_rest"), sh.privat_rest, "w_net_privat_rest_ron", false],
      [t("sec_name_bugetar"), sh.bugetar, "w_net_bugetar_ron", false],
      [t("sec_name_constructii"), sh.constructii, "w_net_constructii_ron", false],
      [t("sec_name_agro_alim"), sh.agro_alim, "w_net_agro_alim_ron", false],
      [t("sec_name_total_upper"), 1.0, "w_net_total_ron", true],
    ];
    document.querySelector("#table-sectors-comp tbody").innerHTML = rows
      .map(([lbl, w, k, isTotal]) => {
        const g = (r28[k] / r25[k] - 1) * 100;
        return `<tr class="${isTotal ? "highlight-row" : ""}">
          <td><strong>${lbl}</strong></td>
          <td>${fmtNum(w * 100, 1)}%</td>
          <td>${fmtNum(r25[k], 0)}</td>
          <td>${fmtNum(r26[k], 0)}</td>
          <td>${fmtNum(r27[k], 0)}</td>
          <td>${fmtNum(r28[k], 0)}</td>
          <td>${fmtSigned(g, 1, "%")}</td>
        </tr>`;
      })
      .join("");

    const ougNames = {
      total: t("sec_name_total_eco"),
      bugetar: t("sec_name_bugetar"),
      privat_total: t("sec_name_privat_total"),
      itc: t("sec_name_itc"),
      constructii: t("sec_name_constructii"),
      agro_alim: t("sec_name_agro_alim"),
      privat_rest: t("sec_name_privat_rest"),
    };
    document.querySelector("#table-oug79 tbody").innerHTML = state.data.structural.oug79_retropolation
      .map(
        (r) => `<tr>
        <td>${ougNames[r.sector] || r.sector}</td>
        <td>${fmtNum(r.beta_step, 4)}</td>
        <td><strong>${fmtNum(r.gamma_factor, 4)}</strong></td>
        <td>${fmtNum(r.r2, 4)}</td>
        <td>${fmtSigned(r.mom_201801_raw_pct, 2, "%")}</td>
        <td>${fmtSigned(r.mom_201801_adj_pct, 2, "%")}</td>
      </tr>`
      )
      .join("");

    document.querySelector("#table-caen tbody").innerHTML = state.data.structural.caen_overlap
      .map(
        (r) => `<tr>
        <td>${t(`wage_type_${r.wage_type}`) || r.wage_type}</td>
        <td>${ougNames[r.sector] || r.sector}</td>
        <td>${fmtNum(r.mean_rev2_2025, 0)}</td>
        <td>${fmtNum(r.mean_rev3_2025, 0)}</td>
        <td>${fmtSigned(r.mean_diff_pct, 3, "%")}</td>
        <td>${fmtNum(r.max_abs_diff_pct, 3)}%</td>
      </tr>`
      )
      .join("");
  }

  // ---- TAB 4: BACKTEST ----
  function renderBacktest() {
    const btRows = tableToObjects(state.data.backtest.metrics_table);
    const tgt = state.btTarget;
    const s = state.btSample;
    const hVal = state.btHorizon;

    let displayRows = [];
    if (hVal === "avg") {
      const grouped = {};
      btRows
        .filter((r) => r.target === tgt && r.sample === s)
        .forEach((r) => {
          if (!grouped[r.model]) grouped[r.model] = [];
          grouped[r.model].push(r);
        });
      displayRows = Object.entries(grouped).map(([model, arr]) => ({
        model,
        n_eval: Math.round(arr.reduce((a, b) => a + (b.n_eval || 0), 0) / arr.length),
        rmse: arr.reduce((a, b) => a + (b.rmse || 0), 0) / arr.length,
        mae: arr.reduce((a, b) => a + (b.mae || 0), 0) / arr.length,
        rrmse_vs_rw: arr.reduce((a, b) => a + (b.rrmse_vs_rw || 0), 0) / arr.length,
        dm_stat: null,
        dm_pval_better: null,
        beats_rw_05: arr.filter((x) => x.beats_rw_05).length >= 3,
        beats_rw_10: arr.filter((x) => x.beats_rw_10).length >= 3,
        dm_note: `${arr.filter((x) => x.beats_rw_05).length}/${arr.length} h`,
      }));
    } else {
      const h = Number(hVal);
      displayRows = btRows.filter((r) => r.target === tgt && r.sample === s && Number(r.horizon) === h);
    }

    displayRows.sort((a, b) => (a.rrmse_vs_rw ?? 99) - (b.rrmse_vs_rw ?? 99));

    const p05 = state.lang === "en" ? "★ p < 0.05" : "★ p < 0,05";
    const p10 = state.lang === "en" ? "p < 0.10" : "p < 0,10";
    document.querySelector("#table-leaderboard tbody").innerHTML = displayRows
      .map((r) => {
        const isOpt = r.model === "RO_LaborCast_Ensemble_Opt";
        const isRw = r.model === "Naive_RW";
        const rCls = r.rrmse_vs_rw < 1 ? "badge-teal" : r.rrmse_vs_rw === 1 ? "badge-slate" : "badge-amber";
        const sig = r.dm_note
          ? `<span class="badge badge-blue">${r.dm_note} (5%)</span>`
          : r.beats_rw_05
          ? `<span class="badge badge-teal">${p05}</span>`
          : r.beats_rw_10
          ? `<span class="badge badge-blue">${p10}</span>`
          : isRw
          ? `<span class="badge badge-slate">${t("badge_ref")}</span>`
          : "—";
        return `<tr class="${isOpt ? "opt-row" : ""}">
          <td><strong>${r.model}</strong></td>
          <td>${r.n_eval ?? "—"}</td>
          <td>${fmtNum(r.rmse, 3)}</td>
          <td>${fmtNum(r.mae, 3)}</td>
          <td><span class="badge ${rCls}">${fmtNum(r.rrmse_vs_rw, 3)}</span></td>
          <td>${r.dm_stat !== null && r.dm_stat !== undefined ? fmtNum(r.dm_stat, 2) : "—"}</td>
          <td>${r.dm_pval_better !== null && r.dm_pval_better !== undefined ? fmtNum(r.dm_pval_better, 4) : "—"}</td>
          <td>${sig}</td>
        </tr>`;
      })
      .join("");

    const horizons = state.data.backtest.horizons;
    const candidates = ["RO_LaborCast_Ensemble_Opt", "BVAR_Minnesota", "SARIMAX_Policy", "ARDL_Direct", "Ridge_ML", "HistGBDT_ML"];
    const datasets = [];
    candidates.forEach((mName, idx) => {
      const pts = horizons.map((h) => {
        const hit = btRows.find((r) => r.target === tgt && r.sample === "full_oos" && Number(r.horizon) === h && r.model === mName);
        return hit ? hit.rrmse_vs_rw : null;
      });
      if (pts.every((v) => v === null)) return;
      datasets.push({
        label: mName,
        data: pts,
        borderColor: MODEL_COLORS[idx % MODEL_COLORS.length],
        backgroundColor: MODEL_COLORS[idx % MODEL_COLORS.length],
        borderWidth: mName === "RO_LaborCast_Ensemble_Opt" ? 3 : 1.9,
        tension: 0.2,
        pointRadius: mName === "RO_LaborCast_Ensemble_Opt" ? 4 : 2.5,
      });
    });

    setChart("rrmseHorizon", "chart-rrmse-horizon", {
      type: "line",
      data: { labels: horizons.map((h) => `h=${h}M`), datasets },
      options: {
        responsive: true,
        maintainAspectRatio: false,
        interaction: { mode: "index", intersect: false },
        plugins: {
          hRefLine: { value: 1.0, color: "#dc2626", text: state.lang === "en" ? "Random Walk (1.00)" : "Random Walk (1,00)" },
        },
        scales: {
          x: { grid: { display: false } },
          y: { title: { display: true, text: "rRMSE vs. Naive_RW" }, grid: { color: "#eef2f7" } },
        },
      },
    });

    renderWeightsChart();
    renderCeeChart();
    renderConformalChart();
  }

  function renderWeightsChart() {
    const tgt = state.btTarget;
    const method = state.weightsMethod;
    const horizons = state.data.backtest.horizons;
    const wRows = state.data.backtest.weights.filter((r) => r.target === tgt && r.method === method);
    const models = [...new Set(wRows.map((r) => r.model))];

    setChart("weights", "chart-weights", {
      type: "bar",
      data: {
        labels: horizons.map((h) => `h=${h}M`),
        datasets: models.map((m, idx) => ({
          label: m,
          data: horizons.map((h) => {
            const hit = wRows.find((r) => Number(r.horizon) === h && r.model === m);
            return hit ? Number((hit.weight * 100).toFixed(1)) : 0;
          }),
          backgroundColor: MODEL_COLORS[idx % MODEL_COLORS.length],
        })),
      },
      options: {
        responsive: true,
        maintainAspectRatio: false,
        scales: {
          x: { stacked: true, grid: { display: false } },
          y: { stacked: true, min: 0, max: 100, title: { display: true, text: t("bt_weight_pct") }, grid: { color: "#eef2f7" } },
        },
      },
    });
  }

  function renderCeeChart() {
    const cp = state.data.backtest.cee_panel;
    const keys = ["h1Q", "h2Q", "h4Q", "h8Q"];
    setChart("ceePool", "chart-cee-pool", {
      type: "bar",
      data: {
        labels: [t("cee_q1"), t("cee_q2"), t("cee_q4"), t("cee_q8")],
        datasets: [
          {
            label: "RO-only Ridge (RMSE pp)",
            data: keys.map((k) => cp.horizons[k].rmse_ro_only_ridge),
            backgroundColor: "#cbd5e1",
            borderRadius: 6,
          },
          {
            label: "CEE-5 Pooled Ridge (RMSE pp)",
            data: keys.map((k) => cp.horizons[k].rmse_cee_pooled_ridge),
            backgroundColor: "#0d9488",
            borderRadius: 6,
          },
        ],
      },
      options: {
        responsive: true,
        maintainAspectRatio: false,
        scales: {
          x: { grid: { display: false } },
          y: { title: { display: true, text: "RMSE (pp YoY)" }, grid: { color: "#eef2f7" } },
        },
      },
    });
    const gains = keys.map((k) => `${k}: −${fmtNum(cp.horizons[k].pool_gain_vs_ro_only_pct, 1)}%`).join(" · ");
    document.getElementById("cee-verdict").innerHTML =
      `<strong>${t("cee_verdict_text")}</strong><br/><span style="font-size:0.77rem;">${t("cee_gain_prefix")}${gains}</span>`;
  }

  function renderConformalChart() {
    const cs = state.data.backtest.conformal_summary;
    const lvls = ["50", "80", "95"];
    setChart("conformal", "chart-conformal", {
      type: "bar",
      data: {
        labels: lvls.map((l) => t("conf_nom_fmt", { l })),
        datasets: [
          {
            label: t("conf_target_lbl"),
            data: lvls.map((l) => Number(l)),
            backgroundColor: "#cbd5e1",
            borderRadius: 6,
          },
          {
            label: t("conf_emp_lbl"),
            data: lvls.map((l) => cs[l].empirical_pct),
            backgroundColor: "#2563eb",
            borderRadius: 6,
          },
        ],
      },
      options: {
        responsive: true,
        maintainAspectRatio: false,
        scales: {
          x: { grid: { display: false } },
          y: { min: 0, max: 105, title: { display: true, text: t("conf_axis_lbl") }, grid: { color: "#eef2f7" } },
        },
      },
    });
  }

  // ---- TAB 5: STRUCTURAL CURVES ----
  function groupScatter(xKey, yKey) {
    const regimes = [
      { name: "Pre-COVID (2007–2019)", color: "#2563eb" },
      { name: "COVID (2020–2021)", color: "#dc2626" },
      { name: "Post-COVID (2022–2026)", color: "#0d9488" },
    ];
    return regimes.map((reg) => ({
      label: reg.name,
      data: state.data.structural.quarterly_scatter
        .filter((r) => r.regime === reg.name && r[xKey] !== null && r[yKey] !== null)
        .map((r) => ({ x: r[xKey], y: r[yKey], q: r.q })),
      backgroundColor: reg.color,
      pointRadius: 4.5,
      pointHoverRadius: 6.5,
    }));
  }

  function renderCurves() {
    renderPhillipsChart();

    setChart("beveridge", "chart-beveridge", {
      type: "scatter",
      data: { datasets: groupScatter("qmean_u_bim_sa", "jvr_total_pct") },
      options: {
        responsive: true,
        maintainAspectRatio: false,
        plugins: {
          tooltip: {
            callbacks: {
              label: (ctx) => `${ctx.raw.q}: u=${fmtNum(ctx.raw.x, 2)}%, JVR=${fmtNum(ctx.raw.y, 2)}%`,
            },
          },
        },
        scales: {
          x: { title: { display: true, text: t("cur_phil_x_u") }, grid: { color: "#eef2f7" } },
          y: { title: { display: true, text: t("cur_bev_y") }, grid: { color: "#eef2f7" } },
        },
      },
    });

    setChart("okun", "chart-okun", {
      type: "scatter",
      data: { datasets: groupScatter("pib_real_qoq_pct", "du_bim") },
      options: {
        responsive: true,
        maintainAspectRatio: false,
        plugins: {
          hRefLine: { value: 0, color: "#cbd5e1", text: "" },
          tooltip: {
            callbacks: {
              label: (ctx) => `${ctx.raw.q}: ${state.lang === "en" ? "GDP" : "PIB"} QoQ=${fmtSigned(ctx.raw.x, 2, "%")}, Δu=${fmtSigned(ctx.raw.y, 2, " pp")}`,
            },
          },
        },
        scales: {
          x: { title: { display: true, text: t("cur_okun_x") }, grid: { color: "#eef2f7" } },
          y: { title: { display: true, text: t("cur_okun_y") }, grid: { color: "#eef2f7" } },
        },
      },
    });

    const fRows = state.data.backtest.fisher_audit.filter((r) => [1, 3, 6, 12, 24].includes(Number(r.horizon)));
    document.querySelector("#table-fisher tbody").innerHTML = fRows
      .slice(0, 18)
      .map(
        (r) => `<tr>
        <td>h=${r.horizon}M</td>
        <td>${r.method}</td>
        <td><span class="badge ${r.kind === "direct" ? "badge-blue" : r.kind === "benchmark" ? "badge-slate" : "badge-teal"}">${r.kind}</span></td>
        <td>${fmtNum(r.rmse, 3)}</td>
        <td>${fmtNum(r.mae, 3)}</td>
        <td>${fmtNum(r.rrmse_vs_rw, 3)}</td>
      </tr>`
      )
      .join("");

    renderVifTable();
  }

  function renderPhillipsChart() {
    const isVu = state.phillipsX === "vu";
    const xKey = isVu ? "beveridge_vu_bim" : "qmean_u_bim_sa";
    const xTitle = isVu ? t("cur_phil_x_vu") : t("cur_phil_x_u");
    setChart("phillips", "chart-phillips", {
      type: "scatter",
      data: { datasets: groupScatter(xKey, "w_priv_yoy") },
      options: {
        responsive: true,
        maintainAspectRatio: false,
        plugins: {
          tooltip: {
            callbacks: {
              label: (ctx) => `${ctx.raw.q}: ${isVu ? "V/U" : "u"}=${fmtNum(ctx.raw.x, isVu ? 3 : 2)}, w_priv=${fmtSigned(ctx.raw.y, 1, "%")}`,
            },
          },
        },
        scales: {
          x: { title: { display: true, text: xTitle }, grid: { color: "#eef2f7" } },
          y: { title: { display: true, text: t("cur_phil_y") }, grid: { color: "#eef2f7" } },
        },
      },
    });
  }

  function renderVifTable() {
    const f = state.vifFilter;
    const rows = state.data.structural.vif_summary.filter((r) => f === "all" || r.target === f);
    document.querySelector("#table-vif tbody").innerHTML = rows
      .map(
        (r) => `<tr>
        <td class="mono">${r.target}</td>
        <td class="mono">${r.feature}</td>
        <td>${r.econ_block}</td>
        <td>#${r.rank_in_target}</td>
        <td><strong>${fmtNum(r.vif, 2)}</strong></td>
        <td><span class="badge ${r.vif < 10 ? "badge-teal" : "badge-red"}">${r.vif < 10 ? t("vif_ok") : t("vif_high")}</span></td>
      </tr>`
      )
      .join("");
  }

  // ---- TAB 6: DOCS & DELIVERABLES ----
  function renderDocs() {
    const lnk = state.data.meta.drive_links;
    const repoUrl = "https://github.com/adicodirlasu/ro-labor-market-model";
    const items = [
      { n: 1, cls: "", url: "./downloads/RO_LaborCast_Research_Paper_2026.pdf", download: true },
      { n: 2, cls: "pptx", url: "./downloads/RO_LaborCast_Prezentare_2026.pptx", download: true },
      { n: 3, cls: "exec", url: "./downloads/Raport_Executiv_Final_RO_LaborCast_2027_2028.pdf", download: true },
      { n: 4, cls: "folder", url: repoUrl, download: false },
      { n: 5, cls: "folder", url: lnk.paper_md, download: false },
      { n: 6, cls: "folder", url: lnk.folder, download: false },
    ];
    document.getElementById("deliverables-grid").innerHTML = items
      .map(
        (it) => `
      <a class="dl-card" href="${it.url}" ${it.download ? "download" : 'target="_blank" rel="noopener"'}>
        <div>
          <span class="dl-type ${it.cls}">${t(`dl${it.n}_type`)}</span>
          <h4 class="mt-16" style="margin-top:10px;">${t(`dl${it.n}_title`)}</h4>
          <p style="margin-top:6px;">${t(`dl${it.n}_desc`)}</p>
        </div>
        <span class="dl-cta">${t(`dl${it.n}_cta`)}</span>
      </a>`
      )
      .join("");
  }

  document.addEventListener("DOMContentLoaded", init);
})();
