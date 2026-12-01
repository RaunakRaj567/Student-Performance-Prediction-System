/**
 * Student Performance Prediction App - Frontend Controller
 * Connects Frontend UI with FastAPI backend and pre-trained pickle models.
 * Automatically places column mode values whenever any input box is left empty.
 */

document.addEventListener("DOMContentLoaded", () => {
  // Global State
  let fieldsMeta = [];
  let rawModes = {};
  let cleanModes = {};
  let currentSampleType = null;

  // DOM Elements
  const apiStatusPill = document.getElementById("apiStatusPill");
  const apiStatusDot = document.getElementById("apiStatusDot");
  const apiStatusText = document.getElementById("apiStatusText");
  const predictionForm = document.getElementById("predictionForm");
  const btnPredict = document.getElementById("btnPredict");
  const btnSpinner = document.getElementById("btnSpinner");
  const btnFillModes = document.getElementById("btnFillModes");
  const btnResetModes = document.getElementById("btnResetModes");
  const toastBanner = document.getElementById("toastBanner");
  const toastMessage = document.getElementById("toastMessage");
  const toastClose = document.getElementById("toastClose");

  // Tab Elements
  const tabButtons = document.querySelectorAll(".tab-btn");
  const tabStructured = document.getElementById("predictionForm");
  const tabRaw45 = document.getElementById("tabRaw45");
  const btnPredictRaw = document.getElementById("btnPredictRaw");

  // Results DOM
  const resExamScore = document.getElementById("resExamScore");
  const scoreGradeTag = document.getElementById("scoreGradeTag");
  const scoreProgressBar = document.getElementById("scoreProgressBar");
  const resPassStatus = document.getElementById("resPassStatus");
  const passConfidenceBar = document.getElementById("passConfidenceBar");
  const passConfidenceText = document.getElementById("passConfidenceText");
  const resGradeLetter = document.getElementById("resGradeLetter");
  const gradeConfidenceBar = document.getElementById("gradeConfidenceBar");
  const gradeConfidenceText = document.getElementById("gradeConfidenceText");
  const resPerformanceLevel = document.getElementById("resPerformanceLevel");
  const levelConfidenceBar = document.getElementById("levelConfidenceBar");
  const levelConfidenceText = document.getElementById("levelConfidenceText");
  const predictionTimestamp = document.getElementById("predictionTimestamp");
  const imputationNotice = document.getElementById("imputationNotice");
  const imputationNoticeText = document.getElementById("imputationNoticeText");

  // Audit and Insights DOM
  const auditCard = document.getElementById("auditCard");
  const auditToggle = document.getElementById("auditToggle");
  const auditCountText = document.getElementById("auditCountText");
  const auditArrow = document.getElementById("auditArrow");
  const auditBody = document.getElementById("auditBody");
  const auditList = document.getElementById("auditList");
  const recList = document.getElementById("recList");

  // -------------------------------------------------------------------------
  // 1. Toast Notification Helper
  // -------------------------------------------------------------------------
  function showToast(message, duration = 4000) {
    toastMessage.textContent = message;
    toastBanner.style.display = "flex";
    if (window.toastTimeout) clearTimeout(window.toastTimeout);
    window.toastTimeout = setTimeout(() => {
      toastBanner.style.display = "none";
    }, duration);
  }

  toastClose.addEventListener("click", () => {
    toastBanner.style.display = "none";
  });

  // -------------------------------------------------------------------------
  // 2. Health Check & Load Mode Metadata
  // -------------------------------------------------------------------------
  async function initApp() {
    try {
      const healthRes = await fetch("/api/health");
      if (healthRes.ok) {
        const healthData = await healthRes.json();
        apiStatusDot.className = "status-dot pulse-green";
        apiStatusText.textContent = "API & 4 Models Connected";
      } else {
        throw new Error("API health check failed");
      }

      const modesRes = await fetch("/api/modes");
      if (!modesRes.ok) throw new Error("Failed to load column modes");
      const modesData = await modesRes.json();

      fieldsMeta = modesData.fields || [];
      rawModes = modesData.raw_modes || {};
      cleanModes = modesData.clean_modes || {};

      renderStructuredForm(fieldsMeta);
      renderRaw45Grid(cleanModes);

      // Run initial default prediction using mode values
      setTimeout(() => {
        executePrediction(true);
      }, 300);

    } catch (err) {
      console.error("Initialization error:", err);
      apiStatusDot.className = "status-dot";
      apiStatusDot.style.backgroundColor = "var(--accent-rose)";
      apiStatusText.textContent = "API Offline / Error";
      showToast("Could not connect to Prediction API. Please ensure the backend is running.", 8000);
    }
  }

  // -------------------------------------------------------------------------
  // 3. Render Categorized Form Fields & Attach Auto-Mode Handlers
  // -------------------------------------------------------------------------
  function renderStructuredForm(fields) {
    const grids = {
      academic: document.getElementById("gridAcademic"),
      study: document.getElementById("gridStudy"),
      lifestyle: document.getElementById("gridLifestyle"),
      exam: document.getElementById("gridExam"),
      demographics: document.getElementById("gridDemographics")
    };

    // Clear existing
    Object.values(grids).forEach(g => { if (g) g.innerHTML = ""; });

    fields.forEach(field => {
      const container = grids[field.category] || grids.academic;
      const group = document.createElement("div");
      group.className = "form-field-group";
      group.id = `group_${field.id}`;

      // Mode label text
      const modeDisplay = field.mode_value !== undefined ? field.mode_value : (rawModes[field.id] ?? "");

      // Label Row
      const labelRow = document.createElement("div");
      labelRow.className = "field-label-row";

      const label = document.createElement("label");
      label.className = "field-label";
      label.htmlFor = `input_${field.id}`;
      label.title = field.description || field.label;
      label.textContent = field.label;

      const modeBadge = document.createElement("button");
      modeBadge.type = "button";
      modeBadge.className = "mode-badge";
      modeBadge.title = `Click to set this column's Mode value (${modeDisplay})`;
      modeBadge.innerHTML = `Mode: <strong>${modeDisplay}</strong>`;

      labelRow.appendChild(label);
      labelRow.appendChild(modeBadge);
      group.appendChild(labelRow);

      // Input Control Wrapper
      const wrapper = document.createElement("div");
      wrapper.className = "input-control-wrapper";

      let inputEl;

      if (field.type === "select") {
        inputEl = document.createElement("select");
        inputEl.className = "form-select";
        inputEl.id = `input_${field.id}`;
        inputEl.name = field.id;

        field.options.forEach(opt => {
          const optEl = document.createElement("option");
          optEl.value = opt;
          optEl.textContent = opt;
          if (String(opt).toLowerCase() === String(modeDisplay).toLowerCase()) {
            optEl.selected = true;
          }
          inputEl.appendChild(optEl);
        });

      } else {
        inputEl = document.createElement("input");
        inputEl.type = "number";
        inputEl.className = "form-input";
        if (field.unit) inputEl.classList.add("has-unit");
        inputEl.id = `input_${field.id}`;
        inputEl.name = field.id;
        inputEl.placeholder = `Mode: ${modeDisplay}`;
        inputEl.value = modeDisplay; // Initialized with mode value

        if (field.min !== undefined) inputEl.min = field.min;
        if (field.max !== undefined) inputEl.max = field.max;
        if (field.step !== undefined) inputEl.step = field.step;

        if (field.unit) {
          const unitSpan = document.createElement("span");
          unitSpan.className = "input-unit";
          unitSpan.textContent = field.unit;
          wrapper.appendChild(unitSpan);
        }
      }

      wrapper.appendChild(inputEl);
      group.appendChild(wrapper);
      container.appendChild(group);

      // =======================================================================
      // CRITICAL REQUIREMENT IMPLEMENTATION:
      // "If user Leaves any input box then automatic place the mode value from that column"
      // =======================================================================
      attachAutoModeBehavior(inputEl, modeDisplay, group);

      // Click on mode badge sets mode
      modeBadge.addEventListener("click", () => {
        inputEl.value = modeDisplay;
        triggerModePlacedAnimation(inputEl, modeDisplay, group);
      });
    });
  }

  /**
   * Attaches blur and change event listeners to automatically place column mode
   * whenever the user leaves an input box empty.
   */
  function attachAutoModeBehavior(inputEl, modeValue, groupEl) {
    inputEl.addEventListener("blur", () => {
      const val = inputEl.value;
      if (val === "" || val === null || val === undefined || (typeof val === "string" && val.trim() === "")) {
        inputEl.value = modeValue;
        triggerModePlacedAnimation(inputEl, modeValue, groupEl);
      }
    });

    // Also handles when user clears input with Backspace/Delete then clicks outside
    inputEl.addEventListener("change", () => {
      const val = inputEl.value;
      if (val === "" || val === null || val === undefined || (typeof val === "string" && val.trim() === "")) {
        inputEl.value = modeValue;
        triggerModePlacedAnimation(inputEl, modeValue, groupEl);
      }
    });
  }

  /**
   * Visually highlights that the column mode was automatically placed
   */
  function triggerModePlacedAnimation(inputEl, modeValue, groupEl) {
    inputEl.classList.remove("flash-mode-placed");
    void inputEl.offsetWidth; // Force CSS reflow
    inputEl.classList.add("flash-mode-placed");

    // Remove any existing floating tooltip
    const existingTooltip = groupEl.querySelector(".floating-mode-tooltip");
    if (existingTooltip) existingTooltip.remove();

    const tooltip = document.createElement("span");
    tooltip.className = "floating-mode-tooltip";
    tooltip.textContent = `⚡ Auto-placed Mode: ${modeValue}`;
    groupEl.appendChild(tooltip);

    setTimeout(() => {
      if (tooltip.parentNode) tooltip.remove();
    }, 2000);
  }

  // -------------------------------------------------------------------------
  // 4. Render 45 Raw Preprocessed Features View
  // -------------------------------------------------------------------------
  function renderRaw45Grid(cleanModesMap) {
    const rawGrid = document.getElementById("rawFeaturesGrid");
    if (!rawGrid) return;
    rawGrid.innerHTML = "";

    Object.entries(cleanModesMap).forEach(([featureName, modeVal]) => {
      const group = document.createElement("div");
      group.className = "form-field-group";

      const labelRow = document.createElement("div");
      labelRow.className = "field-label-row";

      const label = document.createElement("label");
      label.className = "field-label";
      label.textContent = featureName;
      label.title = featureName;

      const badge = document.createElement("span");
      badge.className = "mode-badge";
      badge.textContent = `Mode: ${modeVal}`;

      labelRow.appendChild(label);
      labelRow.appendChild(badge);
      group.appendChild(labelRow);

      const wrapper = document.createElement("div");
      wrapper.className = "input-control-wrapper";

      const input = document.createElement("input");
      input.type = "number";
      input.step = Number.isInteger(modeVal) ? "1" : "0.01";
      input.className = "form-input";
      input.id = `raw_${featureName}`;
      input.dataset.featureName = featureName;
      input.value = modeVal;
      input.placeholder = `Mode: ${modeVal}`;

      // Attach auto-mode placement to raw view as well
      attachAutoModeBehavior(input, modeVal, group);

      wrapper.appendChild(input);
      group.appendChild(wrapper);
      rawGrid.appendChild(group);
    });
  }

  // -------------------------------------------------------------------------
  // 5. Tab Switching
  // -------------------------------------------------------------------------
  tabButtons.forEach(btn => {
    btn.addEventListener("click", () => {
      tabButtons.forEach(b => b.classList.remove("active"));
      btn.classList.add("active");

      const targetTab = btn.dataset.tab;
      if (targetTab === "tab-structured") {
        tabStructured.style.display = "block";
        tabRaw45.style.display = "none";
      } else {
        tabStructured.style.display = "none";
        tabRaw45.style.display = "block";
      }
    });
  });

  // -------------------------------------------------------------------------
  // 6. Action Buttons: Fill Modes, Reset, & Sample Profiles
  // -------------------------------------------------------------------------
  btnFillModes.addEventListener("click", () => {
    let countFilled = 0;
    fieldsMeta.forEach(field => {
      const inputEl = document.getElementById(`input_${field.id}`);
      if (inputEl) {
        const val = inputEl.value;
        if (val === "" || val === null || val === undefined || (typeof val === "string" && val.trim() === "")) {
          const modeVal = field.mode_value !== undefined ? field.mode_value : rawModes[field.id];
          inputEl.value = modeVal;
          const groupEl = document.getElementById(`group_${field.id}`);
          if (groupEl) triggerModePlacedAnimation(inputEl, modeVal, groupEl);
          countFilled++;
        }
      }
    });

    if (countFilled > 0) {
      showToast(`⚡ Automatically placed column mode values into ${countFilled} empty input boxes!`);
    } else {
      showToast("All input boxes already have values!");
    }
  });

  btnResetModes.addEventListener("click", () => {
    fieldsMeta.forEach(field => {
      const inputEl = document.getElementById(`input_${field.id}`);
      if (inputEl) {
        const modeVal = field.mode_value !== undefined ? field.mode_value : rawModes[field.id];
        inputEl.value = modeVal;
        const groupEl = document.getElementById(`group_${field.id}`);
        if (groupEl) triggerModePlacedAnimation(inputEl, modeVal, groupEl);
      }
    });
    showToast("↺ All input boxes reset to column mode values.");
    executePrediction();
  });

  // Sample Profile Chips
  document.querySelectorAll(".sample-chip").forEach(chip => {
    chip.addEventListener("click", async () => {
      const sampleType = chip.dataset.sample;
      try {
        const res = await fetch(`/api/sample/${sampleType}`);
        if (!res.ok) throw new Error("Failed to load sample");
        const json = await res.json();
        const sampleData = json.data;

        // Populate structured inputs
        Object.entries(sampleData).forEach(([key, val]) => {
          const inputEl = document.getElementById(`input_${key}`);
          if (inputEl) {
            inputEl.value = val;
            const groupEl = document.getElementById(`group_${key}`);
            if (groupEl) triggerModePlacedAnimation(inputEl, val, groupEl);
          }
        });

        showToast(`Loaded sample profile: ${sampleType.toUpperCase()} (Title: ${sampleData.title || sampleType})`);
        executePrediction();
      } catch (e) {
        console.error("Error loading sample:", e);
        showToast("Error loading sample profile.");
      }
    });
  });

  // -------------------------------------------------------------------------
  // 7. Prediction Submission Handler
  // -------------------------------------------------------------------------
  predictionForm.addEventListener("submit", (e) => {
    e.preventDefault();
    executePrediction(false);
  });

  if (btnPredictRaw) {
    btnPredictRaw.addEventListener("click", () => {
      executePredictionRaw45();
    });
  }

  /**
   * Collects values from structured inputs.
   * If user left ANY box empty, it automatically places the column mode right here!
   */
  async function executePrediction(isInitial = false) {
    btnSpinner.style.display = "inline-block";
    btnPredict.disabled = true;

    const payload = {};
    let emptyCount = 0;

    fieldsMeta.forEach(field => {
      const inputEl = document.getElementById(`input_${field.id}`);
      if (inputEl) {
        let val = inputEl.value;
        const modeVal = field.mode_value !== undefined ? field.mode_value : rawModes[field.id];

        // If left empty, automatic place the mode value from that column
        if (val === "" || val === null || val === undefined || (typeof val === "string" && val.trim() === "")) {
          val = modeVal;
          inputEl.value = modeVal;
          emptyCount++;
          const groupEl = document.getElementById(`group_${field.id}`);
          if (groupEl) triggerModePlacedAnimation(inputEl, modeVal, groupEl);
        }

        payload[field.id] = val;
      }
    });

    if (emptyCount > 0 && !isInitial) {
      showToast(`⚡ ${emptyCount} empty input boxes were automatically placed with column mode values!`);
    }

    try {
      const response = await fetch("/api/predict", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload)
      });

      if (!response.ok) {
        const errJson = await response.json();
        throw new Error(errJson.detail || "Prediction error");
      }

      const result = await response.json();
      renderPredictionResults(result, payload);

    } catch (err) {
      console.error("Prediction error:", err);
      showToast(`Error: ${err.message}`, 6000);
    } finally {
      btnSpinner.style.display = "none";
      btnPredict.disabled = false;
    }
  }

  /**
   * Prediction handler for the direct 45 features view
   */
  async function executePredictionRaw45() {
    const payload = {};
    const inputs = document.querySelectorAll("#rawFeaturesGrid input");

    inputs.forEach(inp => {
      const fName = inp.dataset.featureName;
      let val = inp.value;
      const modeVal = cleanModes[fName];

      if (val === "" || val === null || val === undefined) {
        val = modeVal;
        inp.value = modeVal;
      }
      payload[fName] = parseFloat(val);
    });

    try {
      const response = await fetch("/api/predict", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload)
      });
      const result = await response.json();
      renderPredictionResults(result, payload);
      showToast("Predicted results updated from 45 features view!");
    } catch (err) {
      showToast(`Error: ${err.message}`);
    }
  }

  // -------------------------------------------------------------------------
  // 8. Render Prediction Results in the UI
  // -------------------------------------------------------------------------
  function renderPredictionResults(result, inputs) {
    const preds = result.predictions;
    if (!preds) return;

    // 1. Exam Score
    const score = Number(preds.exam_score);
    animateScoreValue(score);
    scoreProgressBar.style.width = `${Math.min(100, Math.max(0, score))}%`;

    // Score Tag
    let tagText = "Pass";
    let tagColor = "green";
    if (score >= 90) { tagText = "Outstanding"; tagColor = "blue"; }
    else if (score >= 75) { tagText = "Good"; tagColor = "green"; }
    else if (score >= 60) { tagText = "Average"; tagColor = "amber"; }
    else { tagText = "At Risk"; tagColor = "red"; }
    scoreGradeTag.textContent = tagText;
    scoreGradeTag.className = `metric-tag legend-dot ${tagColor}`;

    // 2. Pass Status
    const passStatus = preds.pass_status;
    resPassStatus.textContent = passStatus.label.toUpperCase();
    resPassStatus.className = `mini-value-badge ${passStatus.label === "Pass" ? "status-pass" : "status-fail"}`;
    passConfidenceBar.style.width = `${passStatus.confidence_pct}%`;
    passConfidenceText.textContent = `Confidence: ${passStatus.confidence_pct}%`;

    // 3. Performance Grade
    const grade = preds.performance_grade;
    resGradeLetter.textContent = grade.label;
    resGradeLetter.className = `grade-letter-badge grade-${grade.label}`;
    gradeConfidenceBar.style.width = `${grade.confidence_pct}%`;
    gradeConfidenceText.textContent = `Confidence: ${grade.confidence_pct}%`;

    // Grade Distribution Bars
    if (grade.probabilities) {
      ["A", "B", "C", "D", "F"].forEach(letter => {
        const p = grade.probabilities[letter] || 0;
        const fillEl = document.getElementById(`dist${letter}`);
        const pctEl = document.getElementById(`distPct${letter}`);
        if (fillEl) fillEl.style.width = `${p}%`;
        if (pctEl) pctEl.textContent = `${p.toFixed(1)}%`;
      });
    }

    // 4. Performance Level
    const level = preds.performance_level;
    resPerformanceLevel.textContent = level.label;
    resPerformanceLevel.className = "mini-value-badge";
    levelConfidenceBar.style.width = `${level.confidence_pct}%`;
    levelConfidenceText.textContent = `Confidence: ${level.confidence_pct}%`;

    // Timestamp
    const now = new Date();
    predictionTimestamp.textContent = `Updated: ${now.toLocaleTimeString()}`;

    // Imputation Audit Summary
    const imputed = result.imputed_fields || [];
    if (imputed.length > 0) {
      auditCard.style.display = "block";
      auditCountText.textContent = `⚡ ${imputed.length} fields auto-imputed with column modes`;
      imputationNoticeText.textContent = `${imputed.length} of ${result.total_fields_count} fields were left empty and automatically assigned their column mode values.`;
      
      auditList.innerHTML = "";
      imputed.forEach(item => {
        const li = document.createElement("li");
        li.innerHTML = `<span>${item.label || item.field}:</span> <strong>${item.mode_value}</strong>`;
        auditList.appendChild(li);
      });
    } else {
      auditCard.style.display = "none";
      imputationNoticeText.textContent = `All input fields were explicitly provided by the user (no mode imputations required).`;
    }

    // Dynamic Recommendations
    generateRecommendations(inputs, score, grade.label);
  }

  // Number Counter Animation
  function animateScoreValue(targetScore) {
    let start = 0;
    const duration = 600;
    const stepTime = 20;
    const steps = duration / stepTime;
    const increment = targetScore / steps;

    const timer = setInterval(() => {
      start += increment;
      if (start >= targetScore) {
        resExamScore.textContent = targetScore.toFixed(2);
        clearInterval(timer);
      } else {
        resExamScore.textContent = start.toFixed(1);
      }
    }, stepTime);
  }

  // Audit Toggle Accordion
  auditToggle.addEventListener("click", () => {
    const isOpen = auditBody.style.display === "block";
    auditBody.style.display = isOpen ? "none" : "block";
    auditArrow.classList.toggle("open", !isOpen);
  });

  // Dynamic Performance Insights & Recommendations
  function generateRecommendations(inputs, score, grade) {
    recList.innerHTML = "";
    const items = [];

    const qCorrect = Number(inputs.questions_correct) || 0;
    const qAttempt = Number(inputs.questions_attempted) || 0;
    const studyHours = Number(inputs.study_hours_per_day) || 0;
    const sleep = Number(inputs.sleep_hours) || 0;
    const screenTime = Number(inputs.daily_screen_time) || 0;

    if (qAttempt > 0 && qCorrect / qAttempt < 0.7) {
      items.push(`<strong>Accuracy Boost:</strong> Answering ${Math.round(qAttempt * 0.85)} correct questions instead of ${qCorrect} would elevate the predicted score by ~${((Math.round(qAttempt * 0.85) - qCorrect) * 1.04).toFixed(0)} points.`);
    }

    if (studyHours < 2) {
      items.push(`<strong>Study Routine:</strong> Current daily study time is ${studyHours} hrs. Increasing daily study to 3–4 hrs has a high positive impact on consistency.`);
    }

    if (sleep < 7) {
      items.push(`<strong>Rest & Recovery:</strong> Sleeping ${sleep} hrs is below the recommended 7.5 hrs. Cognitive memory retention improves with consistent rest.`);
    }

    if (screenTime > 5) {
      items.push(`<strong>Screen Time:</strong> Daily screen time is ${screenTime} hrs. Limiting leisure digital distractions reduces fatigue and anxiety.`);
    }

    if (score >= 85) {
      items.push(`<strong>Excellence Trajectory:</strong> Student is performing in the top percentile (Grade ${grade}). Maintain current mock practice tests.`);
    } else if (score < 60) {
      items.push(`<strong>Intervention Needed:</strong> Student is at risk of failing (< 60). Focus on foundational topics and increasing practice tests completed.`);
    }

    if (items.length === 0) {
      items.push(`<strong>Balanced Profile:</strong> Student exhibits healthy study routines and strong baseline factors.`);
    }

    items.forEach(html => {
      const li = document.createElement("li");
      li.innerHTML = html;
      recList.appendChild(li);
    });
  }

  // Start Application
  initApp();
});
