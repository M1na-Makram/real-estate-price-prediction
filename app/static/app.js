(() => {
  "use strict";

  const SQFT_TO_SQM = 0.092903;
  const QUALITY_LABELS = {
    1: "Very Poor", 2: "Poor", 3: "Fair", 4: "Below Avg", 5: "Average",
    6: "Above Avg", 7: "Good", 8: "Very Good", 9: "Excellent", 10: "Luxury",
  };

  const PRESETS = {
    starter: {
      Neighborhood: "OldTown", BldgType: "1Fam", HouseStyle: "1Story", CentralAir: "Y",
      GrLivArea: 1050, LotArea: 6200, TotalBsmtSF: 800, OverallQual: 5,
      BedroomAbvGr: 2, FullBath: 1, TotRmsAbvGrd: 5, GarageCars: 1,
      YearBuilt: 1940, YearRemodAdd: 1985, Fireplaces: 0,
    },
    family: {
      Neighborhood: "CollgCr", BldgType: "1Fam", HouseStyle: "2Story", CentralAir: "Y",
      GrLivArea: 1750, LotArea: 9800, TotalBsmtSF: 950, OverallQual: 7,
      BedroomAbvGr: 3, FullBath: 2, TotRmsAbvGrd: 7, GarageCars: 2,
      YearBuilt: 2002, YearRemodAdd: 2003, Fireplaces: 1,
    },
    townhouse: {
      Neighborhood: "Somerst", BldgType: "TwnhsE", HouseStyle: "2Story", CentralAir: "Y",
      GrLivArea: 1420, LotArea: 3200, TotalBsmtSF: 720, OverallQual: 7,
      BedroomAbvGr: 2, FullBath: 2, TotRmsAbvGrd: 6, GarageCars: 2,
      YearBuilt: 2006, YearRemodAdd: 2006, Fireplaces: 1,
    },
    premium: {
      Neighborhood: "NridgHt", BldgType: "1Fam", HouseStyle: "2Story", CentralAir: "Y",
      GrLivArea: 2650, LotArea: 13500, TotalBsmtSF: 1500, OverallQual: 9,
      BedroomAbvGr: 4, FullBath: 3, TotRmsAbvGrd: 9, GarageCars: 3,
      YearBuilt: 2007, YearRemodAdd: 2008, Fireplaces: 2,
    },
  };

  let metaCache = null;
  let lastPrediction = null;
  let areaDisplay = "sqft";
  let sessionHistory = [];

  const $ = (id) => document.getElementById(id);

  const fmtUSD = (n) => new Intl.NumberFormat("en-US", {
    style: "currency", currency: "USD", maximumFractionDigits: 0,
  }).format(n);

  const fmtCompactUSD = (n) => (n >= 1000 ? `$${Math.round(n / 1000)}k` : `$${Math.round(n)}`);

  const escapeHTML = (str) => String(str).replace(/[&<>"']/g, (ch) => ({
    "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;",
  }[ch]));

  function formatApiError(detail) {
    if (typeof detail === "string") return detail;
    if (Array.isArray(detail)) {
      return detail.map((err) => {
        const field = Array.isArray(err.loc) ? err.loc.filter((p) => p !== "body").join(".") : "input";
        return field ? `${field}: ${err.msg}` : err.msg;
      }).join(" · ");
    }
    return "Please review the property inputs and try again.";
  }

  // Theme toggle (defaults to luxury dark)
  function initTheme() {
    const saved = localStorage.getItem("ames-theme") || "dark";
    document.documentElement.setAttribute("data-theme", saved);
    $("themeToggle").addEventListener("click", () => {
      const next = document.documentElement.getAttribute("data-theme") === "dark" ? "light" : "dark";
      document.documentElement.setAttribute("data-theme", next);
      localStorage.setItem("ames-theme", next);
    });
  }

  // Tabs
  function switchTab(id) {
    document.querySelectorAll(".tab-panel").forEach((panel) => {
      const active = panel.id === `tab-${id}`;
      panel.hidden = !active;
      panel.classList.toggle("active", active);
    });
    document.querySelectorAll(".nav-tab").forEach((btn) => {
      const active = btn.dataset.tab === id;
      btn.classList.toggle("active", active);
      btn.setAttribute("aria-selected", String(active));
    });
    if (id === "mlops") refreshMonitor();
  }

  function initTabs() {
    const tabs = Array.from(document.querySelectorAll(".nav-tab"));
    tabs.forEach((btn, idx) => {
      btn.addEventListener("click", () => switchTab(btn.dataset.tab));
      btn.addEventListener("keydown", (e) => {
        if (e.key !== "ArrowRight" && e.key !== "ArrowLeft") return;
        e.preventDefault();
        const nextIdx = (idx + (e.key === "ArrowRight" ? 1 : -1) + tabs.length) % tabs.length;
        tabs[nextIdx].focus();
        switchTab(tabs[nextIdx].dataset.tab);
      });
    });
    document.querySelectorAll("[data-tab-link]").forEach((el) => {
      el.addEventListener("click", (e) => {
        e.preventDefault();
        switchTab(el.dataset.tabLink);
      });
    });
  }

  function updateListingCardHeader() {
    const nbCode = $("Neighborhood").value;
    const btCode = $("BldgType").value;
    const hsCode = $("HouseStyle").value;
    const nbLabel = metaCache?.options?.Neighborhood?.[nbCode] || nbCode || "College Creek";
    const btLabel = metaCache?.options?.BldgType?.[btCode] || btCode || "Single-Family";
    const hsLabel = metaCache?.options?.HouseStyle?.[hsCode] || hsCode || "Two story";
    const yr = $("YearBuilt").value || "2002";
    const area = Number($("GrLivArea").value) || 0;

    $("cardNeighborhood").textContent = nbLabel;
    $("cardBldgBadge").textContent = btLabel.replace(" detached", "");
    $("cardHouseStyle").textContent = `${hsLabel} · Built ${yr}`;
    $("specBeds").textContent = $("BedroomAbvGr").value || "0";
    $("specBaths").textContent = $("FullBath").value || "0";
    $("specQual").textContent = `${$("OverallQual").value || 7}/10`;

    if (areaDisplay === "sqm") {
      $("specArea").textContent = Math.round(area * SQFT_TO_SQM).toLocaleString();
      $("specAreaUnit").textContent = "m²";
    } else {
      $("specArea").textContent = area.toLocaleString();
      $("specAreaUnit").textContent = "sq ft";
    }
  }

  function syncQualityBadge(val) {
    const num = Math.max(1, Math.min(10, Number(val) || 7));
    $("qualityBadge").textContent = `${num} · ${QUALITY_LABELS[num] || "Standard"}`;
  }

  function setCentralAir(val) {
    $("CentralAir").value = val;
    document.querySelectorAll(".seg-btn").forEach((btn) => {
      btn.classList.toggle("active", btn.dataset.ac === val);
    });
  }

  function initControls() {
    const areaRange = $("GrLivAreaRange");
    const areaInput = $("GrLivArea");
    areaRange.addEventListener("input", () => {
      areaInput.value = areaRange.value;
      updateListingCardHeader();
    });
    areaInput.addEventListener("input", () => {
      const v = Number(areaInput.value);
      if (!Number.isNaN(v)) areaRange.value = Math.max(400, Math.min(4500, v));
      updateListingCardHeader();
    });

    const qualRange = $("OverallQualRange");
    const qualInput = $("OverallQual");
    qualRange.addEventListener("input", () => {
      qualInput.value = qualRange.value;
      syncQualityBadge(qualRange.value);
      updateListingCardHeader();
    });
    qualInput.addEventListener("input", () => {
      const v = Math.max(1, Math.min(10, Number(qualInput.value) || 7));
      qualRange.value = v;
      syncQualityBadge(v);
      updateListingCardHeader();
    });

    document.querySelectorAll(".seg-btn").forEach((btn) => {
      btn.addEventListener("click", () => setCentralAir(btn.dataset.ac));
    });
    document.querySelectorAll(".preset-chip").forEach((btn) => {
      btn.addEventListener("click", () => applyPreset(btn.dataset.preset, true));
    });
    $("predictForm").addEventListener("input", () => {
      document.querySelectorAll(".preset-chip").forEach((b) => b.classList.remove("active"));
      updateListingCardHeader();
    });
    $("predictForm").addEventListener("change", updateListingCardHeader);

    document.querySelectorAll("[data-unit]").forEach((btn) => {
      btn.addEventListener("click", () => setAreaDisplay(btn.dataset.unit));
    });
    document.querySelectorAll("[data-copy]").forEach((btn) => {
      btn.addEventListener("click", () => copyText(btn.dataset.copy, btn));
    });
    $("clearHistoryBtn").addEventListener("click", () => {
      sessionHistory = [];
      renderHistory();
    });
    $("refreshMonitorBtn").addEventListener("click", refreshMonitor);
    $("prefillFeedbackBtn").addEventListener("click", prefillFeedback);
    $("submitFeedbackBtn").addEventListener("click", submitFeedback);

    // Lightbox
    const lightbox = $("lightbox");
    const closeLightbox = () => { lightbox.hidden = true; };
    document.querySelectorAll(".fig-card").forEach((card) => {
      card.addEventListener("click", () => {
        const img = card.querySelector("img");
        const cap = card.querySelector("figcaption");
        $("lightboxImg").src = img.src;
        $("lightboxImg").alt = img.alt;
        $("lightboxCap").textContent = cap ? cap.textContent : "";
        lightbox.hidden = false;
      });
    });
    $("lightboxClose").addEventListener("click", closeLightbox);
    lightbox.addEventListener("click", (e) => { if (e.target === lightbox) closeLightbox(); });
    document.addEventListener("keydown", (e) => { if (e.key === "Escape" && !lightbox.hidden) closeLightbox(); });
  }

  function setAreaDisplay(mode) {
    areaDisplay = mode;
    $("btnSqft").classList.toggle("active", mode === "sqft");
    $("btnSqm").classList.toggle("active", mode === "sqm");
    updateListingCardHeader();
    if (lastPrediction) renderResult(lastPrediction.data, lastPrediction.payload);
    renderHistory();
  }

  function applyValuesToForm(values) {
    for (const [k, v] of Object.entries(values)) {
      const el = $(k);
      if (el) el.value = v;
    }
    if (values.GrLivArea !== undefined) $("GrLivAreaRange").value = Math.max(400, Math.min(4500, Number(values.GrLivArea)));
    if (values.OverallQual !== undefined) {
      $("OverallQualRange").value = Math.max(1, Math.min(10, Number(values.OverallQual)));
      syncQualityBadge(values.OverallQual);
    }
    if (values.CentralAir) setCentralAir(values.CentralAir);
    updateListingCardHeader();
  }

  function applyPreset(key, autoSubmit = false) {
    const p = PRESETS[key];
    if (!p) return;
    applyValuesToForm(p);
    document.querySelectorAll(".preset-chip").forEach((btn) => {
      btn.classList.toggle("active", btn.dataset.preset === key);
    });
    if (autoSubmit) $("predictForm").requestSubmit();
  }

  function renderRadialRing(targetId, fraction, centerText, subText) {
    const size = 92;
    const stroke = 7;
    const r = (size - stroke) / 2;
    const c = 2 * Math.PI * r;
    const clamped = Math.max(0, Math.min(1, fraction));
    const offset = c * (1 - clamped);
    $(targetId).innerHTML = `
      <svg width="${size}" height="${size}" viewBox="0 0 ${size} ${size}">
        <circle cx="${size / 2}" cy="${size / 2}" r="${r}" fill="none" stroke="var(--border-strong)" stroke-width="${stroke}" />
        <circle cx="${size / 2}" cy="${size / 2}" r="${r}" fill="none" stroke="var(--accent-bright)" stroke-width="${stroke}"
          stroke-linecap="round" stroke-dasharray="${c}" stroke-dashoffset="${offset}"
          transform="rotate(-90 ${size / 2} ${size / 2})" />
        <text x="50%" y="48%" text-anchor="middle" dominant-baseline="middle" font-size="18" font-weight="700" fill="var(--text)">${escapeHTML(centerText)}</text>
        <text x="50%" y="68%" text-anchor="middle" font-size="9" fill="var(--text-muted)" letter-spacing="0.06em">${escapeHTML(subText)}</text>
      </svg>
    `;
  }

  function renderResult(data, payload) {
    $("placeholderMsg").hidden = true;
    $("resultBox").hidden = false;
    $("estPrice").textContent = fmtUSD(data.estimated_price);

    const low = data.prediction_interval.low;
    const high = data.prediction_interval.high;
    const est = data.estimated_price;
    const spreadPct = Math.round(((high - low) / Math.max(est, 1)) * 100);
    const scaleMin = Math.min(35000, low * 0.85);
    const scaleMax = Math.max(520000, high * 1.1);
    const pct = (v) => Math.max(0, Math.min(100, ((v - scaleMin) / (scaleMax - scaleMin)) * 100));

    $("rangeSpread").textContent = `±${Math.round(spreadPct / 2)}% spread`;
    $("rangeFill").style.left = `${pct(low)}%`;
    $("rangeFill").style.width = `${Math.max(4, pct(high) - pct(low))}%`;
    $("rangeMarker").style.left = `${pct(est)}%`;
    $("rangeLow").textContent = fmtUSD(low);
    $("rangeHigh").textContent = fmtUSD(high);

    const mid1 = scaleMin + (scaleMax - scaleMin) * 0.33;
    const mid2 = scaleMin + (scaleMax - scaleMin) * 0.66;
    $("rangeAxis").innerHTML = `
      <span>${fmtCompactUSD(scaleMin)}</span>
      <span>${fmtCompactUSD(mid1)}</span>
      <span>${fmtCompactUSD(mid2)}</span>
      <span>${fmtCompactUSD(scaleMax)}</span>
    `;

    if (areaDisplay === "sqm") {
      $("rateLabel").textContent = "Implied Rate (USD / m²)";
      $("estPpsf").textContent = `${fmtUSD(data.price_per_sqft_estimate / SQFT_TO_SQM)} / m²`;
      $("nbLabel").textContent = "Nbhd Avg (m²)";
      $("nbTrainAvg").textContent = data.neighborhood_avg_ppsf_train
        ? `${fmtUSD(data.neighborhood_avg_ppsf_train / SQFT_TO_SQM)} / m²` : "N/A";
    } else {
      $("rateLabel").textContent = "Implied Rate (USD / sq ft)";
      $("estPpsf").textContent = `${fmtUSD(data.price_per_sqft_estimate)} / sq ft`;
      $("nbLabel").textContent = "Neighborhood Avg";
      $("nbTrainAvg").textContent = data.neighborhood_avg_ppsf_train
        ? `${fmtUSD(data.neighborhood_avg_ppsf_train)} / sq ft` : "N/A";
    }

    $("estLatency").textContent = `${data.latency_ms} ms`;
    $("estCov").textContent = metaCache
      ? `${(metaCache.prediction_interval.test_empirical_coverage * 100).toFixed(1)}%` : "80%";

    $("apiInspector").hidden = false;
    $("curlCode").textContent =
      `curl -X POST ${location.origin}/predict \\\n  -H "Content-Type: application/json" \\\n  -d '${JSON.stringify(payload)}'`;
    $("respCode").textContent = JSON.stringify(data, null, 2);
  }

  function renderHistory() {
    const tbody = $("historyBody");
    if (!sessionHistory.length) {
      tbody.innerHTML = `<tr><td colspan="4" class="muted empty-cell">Run valuations to compare homes side-by-side.</td></tr>`;
      return;
    }
    tbody.innerHTML = sessionHistory.map((h, i) => {
      const areaStr = areaDisplay === "sqm"
        ? `${Math.round(h.area * SQFT_TO_SQM)} m²`
        : `${h.area.toLocaleString()} sq ft`;
      const nbLabel = metaCache?.options?.Neighborhood?.[h.nb] || h.nb;
      return `<tr class="history-row" data-history-idx="${i}" title="Click to reload these inputs">
        <td><strong>${escapeHTML(nbLabel)}</strong></td>
        <td>${escapeHTML(h.type)}</td>
        <td class="num">${areaStr}</td>
        <td class="num"><strong>${fmtUSD(h.price)}</strong></td>
      </tr>`;
    }).join("");

    tbody.querySelectorAll(".history-row").forEach((row) => {
      row.addEventListener("click", () => {
        const item = sessionHistory[Number(row.dataset.historyIdx)];
        if (item?.payload) {
          applyValuesToForm(item.payload);
          $("predictForm").requestSubmit();
        }
      });
    });
  }

  function copyText(elId, btn) {
    navigator.clipboard.writeText($(elId).textContent);
    const old = btn.textContent;
    btn.textContent = "Copied";
    setTimeout(() => { btn.textContent = old; }, 1200);
  }

  function renderModelDiagnostics(data) {
    const rows = data.candidate_comparison || [];
    const tbody = $("modelTableBody");
    tbody.innerHTML = rows.map((r) => {
      const isWin = r.Model === data.selected_model;
      return `<tr class="${isWin ? "winner-row" : ""}">
        <td><strong>${escapeHTML(r.Model)}</strong>${isWin ? `<span class="selected-tag">Winner</span>` : ""}</td>
        <td class="num">${fmtUSD(r.CV_MAE)}</td>
        <td class="num">${fmtUSD(r.CV_RMSE)}</td>
        <td class="num">${Number(r.CV_R2).toFixed(3)}</td>
        <td class="num">${fmtUSD(r.Test_MAE)}</td>
        <td class="num">${fmtUSD(r.Test_RMSE)}</td>
        <td class="num">${Number(r.Test_R2).toFixed(3)}</td>
      </tr>`;
    }).join("");

    // Render radial rings
    const cvR2 = data.cv_metrics?.r2 ?? 0;
    const cov = data.prediction_interval?.test_empirical_coverage ?? 0;
    renderRadialRing("ringCvR2", cvR2, `${(cvR2 * 100).toFixed(1)}%`, "CV R²");
    renderRadialRing("ringCoverage", cov, `${(cov * 100).toFixed(1)}%`, "TARGET 80%");

    if (!rows.length) return;
    const w = 840, h = 280, padL = 66, padB = 46, padT = 36, padR = 24;
    const maxVal = Math.max(...rows.map((r) => Math.max(r.CV_MAE, r.Test_MAE))) * 1.15;
    const plotW = w - padL - padR, plotH = h - padT - padB;
    const ticks = 4;

    const gridLines = Array.from({ length: ticks + 1 }, (_, i) => {
      const val = (maxVal / ticks) * i;
      const y = padT + plotH - (val / maxVal) * plotH;
      return `
        <line x1="${padL}" y1="${y}" x2="${w - padR}" y2="${y}" stroke="var(--border-strong)" stroke-dasharray="${i === 0 ? "none" : "4 5"}" />
        <text x="${padL - 10}" y="${y + 4}" text-anchor="end" font-size="11" fill="var(--text-muted)">${fmtCompactUSD(val)}</text>
      `;
    }).join("");

    const groupW = plotW / rows.length;
    const barW = Math.min(32, groupW * 0.3);

    const bars = rows.map((r, i) => {
      const cx = padL + i * groupW + groupW / 2;
      const h1 = (r.CV_MAE / maxVal) * plotH;
      const h2 = (r.Test_MAE / maxVal) * plotH;
      const label = r.Model.replace(" Regression", "").replace(" (Median)", "");
      return `
        <g class="chart-group" data-idx="${i}" style="cursor:pointer;">
          <rect x="${cx - groupW / 2 + 4}" y="${padT}" width="${groupW - 8}" height="${plotH}" fill="transparent" />
          <rect x="${cx - barW - 3}" y="${padT + plotH - h1}" width="${barW}" height="${h1}" rx="5" fill="url(#goldBar)" />
          <rect x="${cx + 3}" y="${padT + plotH - h2}" width="${barW}" height="${h2}" rx="5" fill="var(--text-muted)" opacity="0.45" />
          <text x="${cx - barW / 2 - 3}" y="${padT + plotH - h1 - 6}" text-anchor="middle" font-size="10" font-weight="600" fill="var(--accent-bright)">${fmtCompactUSD(r.CV_MAE)}</text>
          <text x="${cx + barW / 2 + 3}" y="${padT + plotH - h2 - 6}" text-anchor="middle" font-size="10" font-weight="600" fill="var(--text-muted)">${fmtCompactUSD(r.Test_MAE)}</text>
          <text x="${cx}" y="${h - 16}" text-anchor="middle" font-size="11.5" font-weight="500" fill="var(--text-secondary)">${escapeHTML(label)}</text>
        </g>
      `;
    }).join("");

    const wrap = $("modelSvgWrap");
    wrap.innerHTML = `
      <svg viewBox="0 0 ${w} ${h}" style="width:100%;display:block;" role="img" aria-label="Candidate model comparison chart">
        <defs>
          <linearGradient id="goldBar" x1="0" y1="0" x2="0" y2="1">
            <stop offset="0%" stop-color="#e5c687" />
            <stop offset="100%" stop-color="#9a7432" />
          </linearGradient>
        </defs>
        ${gridLines}
        ${bars}
        <g transform="translate(${w - 235}, 12)">
          <rect x="0" y="0" width="11" height="11" rx="3" fill="url(#goldBar)" />
          <text x="17" y="10" font-size="11" font-weight="500" fill="var(--text-secondary)">5-Fold CV MAE</text>
          <rect x="126" y="0" width="11" height="11" rx="3" fill="var(--text-muted)" opacity="0.45" />
          <text x="143" y="10" font-size="11" font-weight="500" fill="var(--text-secondary)">Test MAE</text>
        </g>
      </svg>
    `;

    const tooltip = $("chartTooltip");
    wrap.querySelectorAll(".chart-group").forEach((group) => {
      const r = rows[Number(group.dataset.idx)];
      group.addEventListener("mouseenter", () => {
        tooltip.innerHTML = `
          <strong>${escapeHTML(r.Model)}</strong><br />
          CV MAE: ${fmtUSD(r.CV_MAE)} · R² ${Number(r.CV_R2).toFixed(3)}<br />
          Test MAE: ${fmtUSD(r.Test_MAE)} · R² ${Number(r.Test_R2).toFixed(3)}
        `;
        tooltip.hidden = false;
      });
      group.addEventListener("mousemove", (e) => {
        const bounds = wrap.parentElement.getBoundingClientRect();
        tooltip.style.left = `${Math.min(bounds.width - 210, Math.max(8, e.clientX - bounds.left + 12))}px`;
        tooltip.style.top = `${Math.max(8, e.clientY - bounds.top - 60)}px`;
      });
      group.addEventListener("mouseleave", () => { tooltip.hidden = true; });
    });
  }

  async function loadMetadata() {
    if (location.protocol === "file:") {
      $("offlineBanner").hidden = false;
      $("hdrModelText").textContent = "Offline Preview";
      return false;
    }
    try {
      const res = await fetch("/metadata");
      if (!res.ok) throw new Error(`HTTP ${res.status}`);
      metaCache = await res.json();
    } catch {
      $("offlineBanner").hidden = false;
      $("hdrModelText").textContent = "Server Unavailable";
      return false;
    }

    $("hdrModelText").textContent = `${metaCache.selected_model} · ${metaCache.model_version}`;
    $("heroR2").textContent = Number(metaCache.cv_metrics.r2).toFixed(3);
    $("heroMae").textContent = fmtCompactUSD(metaCache.test_metrics.mae);
    $("heroCov").textContent = `${(metaCache.prediction_interval.test_empirical_coverage * 100).toFixed(1)}%`;

    const fillSelect = (id, mapObj, defaultVal) => {
      const sel = $(id);
      sel.innerHTML = "";
      for (const [code, label] of Object.entries(mapObj)) {
        const opt = document.createElement("option");
        opt.value = code;
        opt.textContent = label === code ? code : `${label} (${code})`;
        if (code === defaultVal) opt.selected = true;
        sel.appendChild(opt);
      }
    };
    fillSelect("Neighborhood", metaCache.options.Neighborhood, "CollgCr");
    fillSelect("BldgType", metaCache.options.BldgType, "1Fam");
    fillSelect("HouseStyle", metaCache.options.HouseStyle, "2Story");
    updateListingCardHeader();
    renderModelDiagnostics(metaCache);
    return true;
  }

  async function refreshMonitor() {
    if (location.protocol === "file:") return;
    try {
      const res = await fetch("/monitor");
      if (!res.ok) return;
      const m = await res.json();
      $("mPredCount").textContent = m.total_predictions_logged;
      $("mSaleCount").textContent = m.total_actual_sales_logged;
      $("mLatency").textContent = m.latency_ms.avg !== null ? `${m.latency_ms.avg} / ${m.latency_ms.p95} ms` : "—";
      $("mMae").textContent = m.rolling_accuracy.mae_usd !== null
        ? fmtUSD(m.rolling_accuracy.mae_usd)
        : `Base ${fmtUSD(m.rolling_accuracy.baseline_test_mae_usd)}`;

      const badge = $("retrainBadge");
      badge.textContent = m.retraining_recommended ? "RETRAIN RECOMMENDED" : "HEALTHY";
      badge.className = `status-pill ${m.retraining_recommended ? "pill-bad" : "pill-ok"}`;

      const driftKeys = Object.keys(m.feature_drift || {});
      $("driftTableBody").innerHTML = driftKeys.length
        ? driftKeys.map((k) => {
            const d = m.feature_drift[k];
            const ratePct = Math.min(100, d.outside_train_p05_p95_rate * 100);
            return `<tr>
              <td><code>${escapeHTML(k)}</code></td>
              <td class="num">${d.live_mean}</td>
              <td class="num">${d.train_mean}</td>
              <td class="num">${d.z_shift}</td>
              <td class="num">
                <span class="drift-rate">
                  <span class="drift-mini-bar"><span class="drift-mini-fill ${d.drift_flag ? "flagged" : ""}" style="width:${ratePct.toFixed(0)}%"></span></span>
                  ${ratePct.toFixed(1)}%
                </span>
              </td>
              <td><span class="status-pill ${d.drift_flag ? "pill-bad" : "pill-ok"}">${d.drift_flag ? "DRIFT" : "OK"}</span></td>
            </tr>`;
          }).join("")
        : `<tr><td colspan="6" class="muted empty-cell">No prediction traffic logged yet.</td></tr>`;

      $("alertsBox").innerHTML = m.alerts.length
        ? m.alerts.map((a) => `<div class="alert alert-error">${escapeHTML(a)}</div>`).join("")
        : `<p class="muted" style="margin:0;">No active drift, latency, missingness, or accuracy alerts.</p>`;
    } catch { /* silent */ }
  }

  function initFormSubmit() {
    $("predictForm").addEventListener("submit", async (e) => {
      e.preventDefault();
      const errBox = $("errorBox");
      errBox.hidden = true;
      const btn = $("submitBtn");
      const labelSpan = btn.querySelector("span");
      btn.disabled = true;
      labelSpan.textContent = "Calculating…";

      try {
        const formData = new FormData(e.target);
        const payload = {};
        for (const [k, v] of formData.entries()) {
          payload[k] = ["Neighborhood", "BldgType", "HouseStyle", "CentralAir"].includes(k) ? v : Number(v);
        }
        const res = await fetch("/predict", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify(payload),
        });
        const data = await res.json();
        if (!res.ok) {
          errBox.textContent = formatApiError(data.detail);
          errBox.hidden = false;
          return;
        }
        lastPrediction = { data, payload };
        updateListingCardHeader();
        renderResult(data, payload);

        sessionHistory.unshift({
          nb: payload.Neighborhood,
          type: payload.BldgType,
          area: payload.GrLivArea,
          price: data.estimated_price,
          payload,
        });
        sessionHistory = sessionHistory.slice(0, 6);
        renderHistory();
      } catch {
        errBox.textContent = "Could not reach the prediction server. Make sure FastAPI is running.";
        errBox.hidden = false;
      } finally {
        btn.disabled = false;
        labelSpan.textContent = "Generate Valuation (USD)";
      }
    });
  }

  function prefillFeedback() {
    if (!lastPrediction) {
      $("feedbackStatus").textContent = "Run a valuation first.";
      return;
    }
    $("actualSaleInput").value = Math.round(lastPrediction.data.estimated_price * 1.08);
    $("feedbackStatus").textContent = "";
  }

  async function submitFeedback() {
    const val = Number($("actualSaleInput").value);
    if (!lastPrediction || !val) {
      $("feedbackStatus").textContent = "Run a valuation first and enter an observed sale price.";
      return;
    }
    try {
      const res = await fetch("/feedback", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          actual_price_usd: val,
          predicted_price_usd: lastPrediction.data.estimated_price,
          Neighborhood: lastPrediction.payload.Neighborhood,
          BldgType: lastPrediction.payload.BldgType,
        }),
      });
      const data = await res.json();
      $("feedbackStatus").textContent = res.ok
        ? `Recorded. Absolute error: ${fmtUSD(data.abs_error_usd)}`
        : formatApiError(data.detail);
      await refreshMonitor();
    } catch {
      $("feedbackStatus").textContent = "Failed to record feedback.";
    }
  }

  initTheme();
  initTabs();
  initControls();
  initFormSubmit();
  loadMetadata().then((ok) => {
    if (ok) {
      applyPreset("family", true);
      refreshMonitor();
    }
  });
})();
