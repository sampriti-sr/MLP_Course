/**
 * app.js
 * Core UI controller, interactive widgets, progress tracker, quizzes,
 * syntax highlighter, and Pyodide integration for the SVM Interactive Module.
 */

(function () {
  "use strict";

  const STORAGE_KEY = "mlp_svm_module_state_v1";

  const state = loadState();
  let activePracticeTabs = {}; // moduleId -> 'conceptual' | 'application' | 'coding' | 'challenge'
  let playgroundPoints = window.SVMEngine.getPresetDataset("overlap");
  let playgroundDataset = "overlap";
  let addPointClass = 0;

  function loadState() {
    try {
      const raw = localStorage.getItem(STORAGE_KEY);
      if (raw) {
        const parsed = JSON.parse(raw);
        return {
          currentModuleId: parsed.currentModuleId || "m1",
          visitedModules: parsed.visitedModules || ["m1"],
          completedQuizzes: parsed.completedQuizzes || {},
          completedExercises: parsed.completedExercises || {},
          theme: parsed.theme || "light",
          instructorMode: parsed.instructorMode !== undefined ? parsed.instructorMode : true,
        };
      }
    } catch (_) {
      // Ignore storage errors in restricted environments
    }
    return {
      currentModuleId: "m1",
      visitedModules: ["m1"],
      completedQuizzes: {},
      completedExercises: {},
      theme: "light",
      instructorMode: true,
    };
  }

  function saveState() {
    try {
      localStorage.setItem(STORAGE_KEY, JSON.stringify(state));
    } catch (_) {
      // Ignore storage quota errors
    }
  }

  function escapeHtml(str) {
    return String(str)
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;");
  }

  /**
   * Lightweight, deterministic Python syntax highlighter
   */
  function highlightPython(code) {
    const keywords = new Set([
      "from", "import", "as", "def", "return", "for", "in", "if", "elif", "else",
      "try", "except", "True", "False", "None", "and", "or", "not", "with", "assert"
    ]);
    const lines = code.split("\n");
    return lines
      .map((line) => {
        // Split comment first (naive outside quotes check)
        let commentIdx = -1;
        let inSingle = false;
        let inDouble = false;
        for (let i = 0; i < line.length; i++) {
          const ch = line[i];
          if (ch === "'" && !inDouble && line[i - 1] !== "\\") inSingle = !inSingle;
          else if (ch === '"' && !inSingle && line[i - 1] !== "\\") inDouble = !inDouble;
          else if (ch === "#" && !inSingle && !inDouble) {
            commentIdx = i;
            break;
          }
        }
        const codePart = commentIdx >= 0 ? line.slice(0, commentIdx) : line;
        const commentPart = commentIdx >= 0 ? line.slice(commentIdx) : "";

        // Tokenize strings, words, numbers
        const tokenRegex = /("(?:\\.|[^"])*"|'(?:\\.|[^'])*'|\b\d+(?:\.\d+)?\b|\b[A-Za-z_][A-Za-z0-9_]*\b)/g;
        let out = "";
        let lastIndex = 0;
        let match;
        while ((match = tokenRegex.exec(codePart)) !== null) {
          out += escapeHtml(codePart.slice(lastIndex, match.index));
          const tok = match[0];
          if (tok.startsWith('"') || tok.startsWith("'")) {
            out += `<span class="tok-str">${escapeHtml(tok)}</span>`;
          } else if (/^\d/.test(tok)) {
            out += `<span class="tok-num">${escapeHtml(tok)}</span>`;
          } else if (keywords.has(tok)) {
            out += `<span class="tok-kw">${escapeHtml(tok)}</span>`;
          } else if (
            codePart[match.index + tok.length] === "(" ||
            ["SVC", "NuSVC", "LinearSVC", "Pipeline", "StandardScaler", "MinMaxScaler", "GridSearchCV", "StratifiedShuffleSplit"].includes(tok)
          ) {
            out += `<span class="tok-fn">${escapeHtml(tok)}</span>`;
          } else {
            out += escapeHtml(tok);
          }
          lastIndex = match.index + tok.length;
        }
        out += escapeHtml(codePart.slice(lastIndex));
        if (commentPart) {
          out += `<span class="tok-com">${escapeHtml(commentPart)}</span>`;
        }
        return out;
      })
      .join("\n");
  }

  /* =========================================================================
     Theme & Instructor Mode
     ========================================================================= */
  function applyTheme() {
    document.documentElement.setAttribute("data-theme", state.theme);
    const btn = document.getElementById("themeToggleBtn");
    if (btn) {
      btn.textContent = state.theme === "dark" ? "Light Mode" : "Dark Mode";
    }
  }

  function applyInstructorMode() {
    document.body.classList.toggle("instructor-mode", state.instructorMode);
    const btn = document.getElementById("instructorToggleBtn");
    if (btn) {
      btn.classList.toggle("active", state.instructorMode);
      btn.textContent = state.instructorMode ? "Instructor Mode: ON" : "Instructor Mode: OFF";
    }
  }

  /* =========================================================================
     Sidebar & Progress
     ========================================================================= */
  function renderSidebar() {
    const navEl = document.getElementById("sidebarNav");
    if (!navEl) return;

    const totalQuizzes = window.SVM_MODULES.length;
    const doneQuizzes = Object.keys(state.completedQuizzes).length;
    const totalCode = window.SVM_MODULES.reduce((acc, m) => acc + m.practice.coding.length, 0);
    const doneCode = Object.keys(state.completedExercises).length;
    const visitedCount = state.visitedModules.length;

    const totalItems = window.SVM_MODULES.length + totalQuizzes + totalCode;
    const completedItems = visitedCount + doneQuizzes + doneCode;
    const pct = Math.min(100, Math.round((completedItems / totalItems) * 100));

    document.getElementById("progressPct").textContent = `${pct}%`;
    document.getElementById("progressFill").style.width = `${pct}%`;

    let html = `<div class="nav-group-label">Course Modules</div>`;
    window.SVM_MODULES.forEach((mod) => {
      const isActive = mod.id === state.currentModuleId;
      const isDone = Boolean(state.completedQuizzes[mod.id] && state.completedExercises[mod.practice.coding[0]?.id]);
      html += `
        <div class="nav-module-item ${isActive ? "active" : ""}">
          <button class="nav-module-btn ${isActive ? "active" : ""} ${isDone ? "completed" : ""}" data-mod-id="${mod.id}">
            <span class="nav-num">${isDone ? "✓" : mod.number}</span>
            <span class="nav-meta">
              <span class="nav-title">${escapeHtml(mod.shortTitle)}</span>
              <span class="nav-sub">${escapeHtml(mod.level)} · ${mod.estimatedTime}</span>
            </span>
          </button>
          <div class="nav-sub-links">
            <a href="#concepts-top" class="nav-sub-pill" data-jump="concepts">Concepts</a>
            <a href="#practice-${mod.id}" class="nav-sub-pill" data-jump="practice">Practice Lab</a>
          </div>
        </div>
      `;
    });

    navEl.innerHTML = html;

    navEl.querySelectorAll(".nav-module-btn").forEach((btn) => {
      btn.addEventListener("click", () => {
        selectModule(btn.getAttribute("data-mod-id"));
        closeMobileSidebar();
      });
    });

    navEl.querySelectorAll(".nav-sub-pill").forEach((link) => {
      link.addEventListener("click", (e) => {
        e.preventDefault();
        const targetId = link.getAttribute("href").slice(1);
        const target = document.getElementById(targetId);
        if (target) target.scrollIntoView({ behavior: "smooth", block: "start" });
        closeMobileSidebar();
      });
    });
  }

  function selectModule(modId, scrollTarget) {
    state.currentModuleId = modId;
    if (!state.visitedModules.includes(modId)) {
      state.visitedModules.push(modId);
    }
    saveState();
    renderSidebar();
    renderCurrentModule();
    if (scrollTarget) {
      setTimeout(() => {
        const el = document.getElementById(scrollTarget);
        if (el) el.scrollIntoView({ behavior: "smooth", block: "start" });
      }, 40);
    } else {
      window.scrollTo({ top: 0, behavior: "smooth" });
    }
  }

  /* =========================================================================
     Module Rendering
     ========================================================================= */
  function renderCurrentModule() {
    const mod = window.SVM_MODULES.find((m) => m.id === state.currentModuleId) || window.SVM_MODULES[0];
    const modIdx = window.SVM_MODULES.indexOf(mod);
    const container = document.getElementById("moduleContainer");
    if (!container) return;

    const prevMod = modIdx > 0 ? window.SVM_MODULES[modIdx - 1] : null;
    const nextMod = modIdx < window.SVM_MODULES.length - 1 ? window.SVM_MODULES[modIdx + 1] : null;

    let html = `
      <header class="module-hero" id="concepts-top">
        <div class="module-kicker">
          <span class="tag tag-core">Module ${mod.number} of ${window.SVM_MODULES.length}</span>
          <span class="tag ${mod.level.includes("Advanced") ? "tag-advanced" : "tag-core"}">${escapeHtml(mod.level)}</span>
          <span class="tag tag-source">${escapeHtml(mod.sourceRef)}</span>
        </div>
        <h1>${escapeHtml(mod.title)}</h1>
        <p class="module-lead">${escapeHtml(mod.subtitle)}</p>

        <div class="objectives-box">
          <h3>Learning Objectives</h3>
          <ul class="objectives-list">
            ${mod.objectives.map((obj) => `<li>${escapeHtml(obj)}</li>`).join("")}
          </ul>
        </div>

        <div class="quick-jump-strip">
          <a href="#practice-${mod.id}" class="btn btn-primary btn-sm">Jump to Section-End Practice Lab &darr;</a>
          <button type="button" class="btn btn-sm" id="heroCheatsheetBtn">Open SVM API Cheatsheet</button>
        </div>
      </header>
    `;

    mod.sections.forEach((sec) => {
      html += renderSection(sec);
    });

    html += renderQuiz(mod.quiz);

    html += `
      <section class="takeaways-box">
        <h3>Key Takeaways — Module ${mod.number} Revision Summary</h3>
        <ul>
          ${mod.takeaways.map((t) => `<li>${escapeHtml(t)}</li>`).join("")}
        </ul>
      </section>
    `;

    html += renderPracticeArea(mod);

    html += `
      <nav class="module-pager" aria-label="Module navigation">
        ${
          prevMod
            ? `<button class="btn" data-pager-mod="${prevMod.id}">&larr; Module ${prevMod.number}: ${escapeHtml(prevMod.shortTitle)}</button>`
            : `<span></span>`
        }
        ${
          nextMod
            ? `<button class="btn btn-primary" data-pager-mod="${nextMod.id}">Module ${nextMod.number}: ${escapeHtml(nextMod.shortTitle)} &rarr;</button>`
            : `<button class="btn btn-primary" id="finishBannerBtn">All 6 Modules Explored ✓</button>`
        }
      </nav>
    `;

    container.innerHTML = html;

    // Bind events inside module
    bindSectionEvents(mod);
    mountInteractiveWidgets(mod);

    if (window.MathJax && typeof window.MathJax.typesetPromise === "function") {
      window.MathJax.typesetPromise([container]).catch(() => {});
    }
  }

  function renderSection(sec) {
    const isAdv = sec.badge.toLowerCase().includes("advanced") || sec.badge.toLowerCase().includes("diagnostic");
    let html = `
      <section class="concept-section" id="${sec.id}">
        <div class="section-header-row">
          <h2>${escapeHtml(sec.title)}</h2>
          <span class="tag ${isAdv ? "tag-advanced" : "tag-core"}">${escapeHtml(sec.badge)}</span>
        </div>
    `;

    if (sec.wwh) {
      html += `
        <div class="wwh-grid">
          <div class="wwh-card"><strong>Why It Matters</strong><p>${escapeHtml(sec.wwh.why)}</p></div>
          <div class="wwh-card"><strong>When To Use</strong><p>${escapeHtml(sec.wwh.when)}</p></div>
          <div class="wwh-card"><strong>How In sklearn</strong><p>${escapeHtml(sec.wwh.how)}</p></div>
        </div>
      `;
    }

    html += sec.bodyHtml || "";

    if (sec.interactiveWidget) {
      html += `<div class="lab-panel" id="widget-host-${sec.interactiveWidget}"></div>`;
    }

    if (sec.code) {
      html += `
        <div class="code-card">
          <div class="code-card-header">
            <span class="mono">${escapeHtml(sec.code.title)}</span>
            <div class="code-actions">
              <button type="button" class="code-btn copy-code-btn" data-code="${encodeURIComponent(sec.code.snippet)}">Copy</button>
            </div>
          </div>
          <pre><code>${highlightPython(sec.code.snippet)}</code></pre>
          <div class="step-walkthrough">
            <div class="step-walkthrough-title">Step-by-Step Code Walkthrough</div>
            <ol class="step-list">
              ${sec.code.steps.map((s) => `<li>${s}</li>`).join("")}
            </ol>
          </div>
        </div>
      `;
    }

    if (sec.misconception) {
      html += `
        <div class="callout callout-misconception">
          <div class="callout-title">&#9888; ${escapeHtml(sec.misconception.title)}</div>
          <div>${sec.misconception.body}</div>
        </div>
      `;
    }

    if (sec.instructor) {
      html += `
        <div class="callout callout-instructor instructor-only">
          <div class="callout-title"><span class="instructor-badge">Instructor Prompt</span> Live Class Discussion</div>
          <p style="margin-bottom:0.4rem;"><strong>Ask the Class:</strong> ${escapeHtml(sec.instructor.prompt)}</p>
          <p style="margin:0;"><strong>Teaching Follow-Up:</strong> ${escapeHtml(sec.instructor.followUp)}</p>
        </div>
      `;
    }

    html += `</section>`;
    return html;
  }

  function renderQuiz(quiz) {
    const saved = state.completedQuizzes[quiz.id];
    return `
      <section class="concept-section" id="${quiz.id}">
        <div class="section-header-row">
          <h2>Quick Knowledge Check</h2>
          <span class="tag tag-core">Instant Feedback</span>
        </div>
        <div class="quiz-card" data-quiz-id="${quiz.id}">
          <div class="quiz-question">${escapeHtml(quiz.question)}</div>
          <div class="quiz-options">
            ${quiz.options
              .map(
                (opt, i) => `
              <button type="button" class="quiz-opt ${saved && saved.selected === i ? (opt.correct ? "correct" : "wrong") : ""}" data-opt-idx="${i}">
                ${String.fromCharCode(65 + i)}. ${escapeHtml(opt.text)}
              </button>
            `
              )
              .join("")}
          </div>
          <div class="quiz-feedback ${saved ? "show " + (quiz.options[saved.selected]?.correct ? "ok" : "err") : ""}">
            ${saved ? escapeHtml(quiz.options[saved.selected]?.reason || "") : ""}
          </div>
        </div>
      </section>
    `;
  }

  function renderPracticeArea(mod) {
    const activeTab = activePracticeTabs[mod.id] || "conceptual";
    const tabs = [
      { key: "conceptual", label: `1. Conceptual (${mod.practice.conceptual.length})` },
      { key: "application", label: `2. Application (${mod.practice.application.length})` },
      { key: "coding", label: `3. Coding Lab (${mod.practice.coding.length})` },
      { key: "challenge", label: `4. Challenge (${mod.practice.challenge.length})` },
    ];

    return `
      <section class="practice-area" id="practice-${mod.id}">
        <div class="section-header-row">
          <h2>Section-End Practice Lab — Module ${mod.number}</h2>
          <a href="#concepts-top" class="btn btn-sm">&uarr; Back to Concepts</a>
        </div>
        <p style="color:var(--text-secondary);font-size:0.92rem;margin-bottom:1rem;">
          Attempt each problem first before revealing progressive hints or the complete explanation. Coding labs execute live in-browser via Python + <code>scikit-learn</code>.
        </p>
        <div class="practice-tabs" role="tablist">
          ${tabs
            .map(
              (t) => `<button type="button" class="tab-btn ${activeTab === t.key ? "active" : ""}" data-practice-tab="${t.key}">${t.label}</button>`
            )
            .join("")}
        </div>
        <div id="practice-tab-body-${mod.id}">
          ${renderPracticeTabContent(mod, activeTab)}
        </div>
      </section>
    `;
  }

  function renderPracticeTabContent(mod, tabKey) {
    const items = mod.practice[tabKey] || [];
    if (tabKey === "coding") {
      return items
        .map((ex, idx) => {
          const isSolved = Boolean(state.completedExercises[ex.id]);
          return `
            <div class="exercise-card" id="ex-${ex.id}">
              <div class="exercise-meta">
                <strong>Coding Task ${idx + 1}: ${escapeHtml(ex.title)}</strong>
                <span class="tag ${isSolved ? "tag-advanced" : "tag-source"}" id="badge-${ex.id}">
                  ${isSolved ? "Verified ✓" : "Executable Python"}
                </span>
              </div>
              <p>${ex.prompt}</p>
              <p style="font-size:0.84rem;color:var(--text-muted);"><strong>Constraints:</strong> ${ex.constraints}</p>

              <div class="py-cell">
                <div class="py-cell-toolbar">
                  <span class="mono" style="font-size:0.78rem;color:var(--text-secondary);">python3 (scikit-learn + numpy)</span>
                  <div class="btn-row">
                    <button type="button" class="btn btn-sm py-reset-btn" data-ex-id="${ex.id}">Reset Starter</button>
                    <button type="button" class="btn btn-primary btn-sm py-run-btn" data-ex-id="${ex.id}">&#9654; Run &amp; Check</button>
                  </div>
                </div>
                <textarea class="py-cell-editor" id="editor-${ex.id}" spellcheck="false">${escapeHtml(ex.starterCode)}</textarea>
                <div class="py-cell-output hidden" id="out-${ex.id}"></div>
              </div>

              ${renderProgressiveReveals(ex)}
            </div>
          `;
        })
        .join("");
    }

    return items
      .map(
        (q, idx) => `
      <div class="exercise-card" id="ex-${q.id}">
        <div class="exercise-meta">
          <strong>${tabKey.charAt(0).toUpperCase() + tabKey.slice(1)} ${idx + 1}: ${escapeHtml(q.title)}</strong>
          <span class="tag tag-source">Self-Check</span>
        </div>
        <p>${q.prompt}</p>
        <textarea class="exercise-attempt-input" data-attempt-id="${q.id}" placeholder="Draft your reasoning or justification here before revealing hints/solution..."></textarea>
        ${renderProgressiveReveals(q)}
      </div>
    `
      )
      .join("");
  }

  function renderProgressiveReveals(item) {
    const hints = item.hints || [];
    const solutionBody = item.solution || item.solutionExplanation || "";
    return `
      <div class="btn-row" style="margin-top:0.5rem;">
        ${hints.length ? `<button type="button" class="btn btn-sm reveal-hint-btn" data-target="${item.id}" data-step="0">Show Hint (1/${hints.length})</button>` : ""}
        <button type="button" class="btn btn-sm reveal-sol-btn" data-target="${item.id}">Reveal Explanation</button>
      </div>
      ${hints
        .map(
          (h, i) => `
        <div class="reveal-panel hint-panel" id="hint-${item.id}-${i}">
          <strong>Hint ${i + 1}:</strong> ${h}
        </div>
      `
        )
        .join("")}
      <div class="reveal-panel solution-panel" id="sol-${item.id}">
        <strong>Why This Works:</strong> ${solutionBody}
      </div>
    `;
  }

  /* =========================================================================
     Event Binding for Modules, Quizzes & Practice Labs
     ========================================================================= */
  function bindSectionEvents(mod) {
    const heroBtn = document.getElementById("heroCheatsheetBtn");
    if (heroBtn) heroBtn.addEventListener("click", openCheatsheet);

    document.querySelectorAll(".copy-code-btn").forEach((btn) => {
      btn.addEventListener("click", async () => {
        const raw = decodeURIComponent(btn.getAttribute("data-code"));
        try {
          await navigator.clipboard.writeText(raw);
          btn.textContent = "Copied!";
          setTimeout(() => (btn.textContent = "Copy"), 1500);
        } catch (_) {
          btn.textContent = "Select & Copy";
        }
      });
    });

    // Quiz clicks
    const quizCard = document.querySelector(`.quiz-card[data-quiz-id="${mod.quiz.id}"]`);
    if (quizCard) {
      quizCard.querySelectorAll(".quiz-opt").forEach((optBtn) => {
        optBtn.addEventListener("click", () => {
          const idx = Number(optBtn.getAttribute("data-opt-idx"));
          const chosen = mod.quiz.options[idx];
          quizCard.querySelectorAll(".quiz-opt").forEach((b) => b.classList.remove("correct", "wrong"));
          optBtn.classList.add(chosen.correct ? "correct" : "wrong");
          const fb = quizCard.querySelector(".quiz-feedback");
          fb.textContent = chosen.reason;
          fb.className = `quiz-feedback show ${chosen.correct ? "ok" : "err"}`;
          if (chosen.correct) {
            state.completedQuizzes[mod.id] = { selected: idx };
            saveState();
            renderSidebar();
          }
        });
      });
    }

    // Practice Tabs
    const practiceSection = document.getElementById(`practice-${mod.id}`);
    if (practiceSection) {
      practiceSection.querySelectorAll(".tab-btn").forEach((tabBtn) => {
        tabBtn.addEventListener("click", () => {
          const tabKey = tabBtn.getAttribute("data-practice-tab");
          activePracticeTabs[mod.id] = tabKey;
          practiceSection.querySelectorAll(".tab-btn").forEach((b) => b.classList.remove("active"));
          tabBtn.classList.add("active");
          const body = document.getElementById(`practice-tab-body-${mod.id}`);
          body.innerHTML = renderPracticeTabContent(mod, tabKey);
          bindPracticeBodyEvents(mod, body);
          if (window.MathJax && typeof window.MathJax.typesetPromise === "function") {
            window.MathJax.typesetPromise([body]).catch(() => {});
          }
        });
      });
      bindPracticeBodyEvents(mod, document.getElementById(`practice-tab-body-${mod.id}`));
    }

    // Pager
    document.querySelectorAll("[data-pager-mod]").forEach((btn) => {
      btn.addEventListener("click", () => {
        selectModule(btn.getAttribute("data-pager-mod"));
      });
    });
  }

  function bindPracticeBodyEvents(mod, container) {
    if (!container) return;

    container.querySelectorAll(".reveal-hint-btn").forEach((btn) => {
      btn.addEventListener("click", () => {
        const id = btn.getAttribute("data-target");
        const step = Number(btn.getAttribute("data-step"));
        const panel = document.getElementById(`hint-${id}-${step}`);
        if (panel) panel.classList.add("show");
        const nextPanel = document.getElementById(`hint-${id}-${step + 1}`);
        if (nextPanel) {
          btn.setAttribute("data-step", String(step + 1));
          const total = container.querySelectorAll(`[id^="hint-${id}-"]`).length;
          btn.textContent = `Show Hint (${step + 2}/${total})`;
        } else {
          btn.disabled = true;
          btn.textContent = "All Hints Shown";
        }
      });
    });

    container.querySelectorAll(".reveal-sol-btn").forEach((btn) => {
      btn.addEventListener("click", () => {
        const id = btn.getAttribute("data-target");
        const sol = document.getElementById(`sol-${id}`);
        if (sol) {
          const showing = sol.classList.toggle("show");
          btn.textContent = showing ? "Hide Explanation" : "Reveal Explanation";
        }
      });
    });

    container.querySelectorAll(".py-reset-btn").forEach((btn) => {
      btn.addEventListener("click", () => {
        const exId = btn.getAttribute("data-ex-id");
        const ex = mod.practice.coding.find((c) => c.id === exId);
        const editor = document.getElementById(`editor-${exId}`);
        if (ex && editor) editor.value = ex.starterCode;
      });
    });

    container.querySelectorAll(".py-run-btn").forEach((btn) => {
      btn.addEventListener("click", async () => {
        const exId = btn.getAttribute("data-ex-id");
        const ex = mod.practice.coding.find((c) => c.id === exId);
        const editor = document.getElementById(`editor-${exId}`);
        const outEl = document.getElementById(`out-${exId}`);
        if (!ex || !editor || !outEl) return;

        btn.disabled = true;
        btn.textContent = "Running...";
        outEl.className = "py-cell-output";
        outEl.textContent = "Initializing Python + scikit-learn runtime (first run downloads ~15 MB from Pyodide CDN)...";

        try {
          const res = await window.PyodideRunner.runCode(editor.value, ex.testCode);
          outEl.textContent = res.output;
          if (!res.ok) {
            outEl.classList.add("is-error");
          } else if (res.passedTests) {
            outEl.classList.add("is-pass");
            state.completedExercises[ex.id] = true;
            saveState();
            const badge = document.getElementById(`badge-${ex.id}`);
            if (badge) {
              badge.className = "tag tag-advanced";
              badge.textContent = "Verified ✓";
            }
            renderSidebar();
          }
        } catch (err) {
          outEl.classList.add("is-error");
          outEl.textContent = err.message || String(err);
        } finally {
          btn.disabled = false;
          btn.innerHTML = "&#9654; Run &amp; Check";
        }
      });
    });
  }

  /* =========================================================================
     Interactive Widgets Mount Logic
     ========================================================================= */
  function mountInteractiveWidgets(mod) {
    mod.sections.forEach((sec) => {
      if (!sec.interactiveWidget) return;
      const host = document.getElementById(`widget-host-${sec.interactiveWidget}`);
      if (!host) return;
      switch (sec.interactiveWidget) {
        case "estimator-picker":
          mountEstimatorPicker(host);
          break;
        case "svm-playground":
          mountSVMPlayground(host);
          break;
        case "gamma-calculator":
          mountGammaCalculator(host);
          break;
        case "nusvc-simulator":
          mountNuSVCSimulator(host);
          break;
        case "linearsvc-matrix":
          mountLinearSVCMatrix(host);
          break;
        case "multiclass-diagram":
          mountMulticlassDiagram(host);
          break;
        case "digit-flattener":
          mountDigitFlattener(host);
          break;
        case "mnist-cm-explorer":
          mountMnistCMExplorer(host);
          break;
        case "gridsearch-heatmap":
          mountGridSearchHeatmap(host);
          break;
      }
    });
  }

  /* Widget 1: Scenario-Based Estimator Selector */
  function mountEstimatorPicker(host) {
    host.innerHTML = `
      <div class="lab-header">
        <span class="lab-title">Interactive Decision Exercise: Pick the Right SVM Estimator</span>
        <span class="tag tag-core">Scenario Advisor</span>
      </div>
      <div style="display:grid;grid-template-columns:repeat(auto-fit,minmax(200px,1fr));gap:0.75rem;margin-bottom:0.9rem;">
        <div class="control-group">
          <div class="control-label-row"><span>1. Training Sample Size (N)</span></div>
          <select id="ep-size">
            <option value="small">Small / Medium (&le; 15,000 samples)</option>
            <option value="large">Large (&gt; 50,000 samples)</option>
          </select>
        </div>
        <div class="control-group">
          <div class="control-label-row"><span>2. Boundary Geometry</span></div>
          <select id="ep-geom">
            <option value="nonlinear">Non-linear (curves / interactions)</option>
            <option value="linear">Linearly separable / high-dim text</option>
          </select>
        </div>
        <div class="control-group">
          <div class="control-label-row"><span>3. Regularization Control</span></div>
          <select id="ep-param">
            <option value="c">Tune penalty cost C (standard)</option>
            <option value="nu">Bound margin error &amp; SV fraction (&nu;)</option>
          </select>
        </div>
      </div>
      <div id="ep-output" class="callout callout-tip" style="margin:0;"></div>
    `;

    function update() {
      const sz = document.getElementById("ep-size").value;
      const geom = document.getElementById("ep-geom").value;
      const param = document.getElementById("ep-param").value;
      const out = document.getElementById("ep-output");

      let rec = "SVC(kernel='rbf', C=1.0)";
      let why = "Small/medium dataset with non-linear structure is the sweet spot for libsvm-backed SVC with an RBF kernel.";
      let warn = "";

      if (sz === "large" && geom === "linear") {
        rec = "LinearSVC(penalty='l2', loss='squared_hinge', dual=False)";
        why = "Backed by liblinear, LinearSVC scales linearly with large N and uses dual=False (primal) when n_samples > n_features.";
      } else if (sz === "large" && geom === "nonlinear") {
        rec = "Kernel approximation + LinearSVC (or subsample for SVC)";
        why = "libsvm inside SVC/NuSVC scales ~O(N² to N³) and becomes slow past ~30k samples.";
        warn = " Note: LinearSVC itself only supports linear boundaries.";
      } else if (param === "nu") {
        rec = `NuSVC(nu=0.25, kernel='${geom === "linear" ? "linear" : "rbf"}')`;
        why = "NuSVC uses libsvm just like SVC, replacing C with nu ∈ (0, 1] to enforce an upper bound on margin errors and lower bound on support vectors.";
      } else if (geom === "linear") {
        rec = "LinearSVC(dual=False) or SVC(kernel='linear', C=1.0)";
        why = "Both learn a linear hyperplane; LinearSVC is faster via liblinear (OvR), while SVC(kernel='linear') uses libsvm (OvO).";
      }

      out.innerHTML = `
        <div class="callout-title">Recommended Estimator: <code>${rec}</code></div>
        <p style="margin:0;">${why}${warn}</p>
      `;
    }
    ["ep-size", "ep-geom", "ep-param"].forEach((id) => document.getElementById(id).addEventListener("change", update));
    update();
  }

  /* Widget 2: Live 2D SVM Playground */
  function mountSVMPlayground(host) {
    host.innerHTML = `
      <div class="lab-header">
        <span class="lab-title">Live 2D SVM Decision Boundary &amp; Support Vector Lab</span>
        <div class="btn-row">
          <button type="button" class="btn btn-sm active" id="pg-add-0">Click Adds: Blue (0)</button>
          <button type="button" class="btn btn-sm" id="pg-add-1">Click Adds: Red (1)</button>
          <button type="button" class="btn btn-sm" id="pg-reset">Reset Points</button>
        </div>
      </div>
      <div class="svm-playground-grid">
        <div>
          <div class="canvas-frame">
            <canvas id="svmCanvas" width="480" height="360"></canvas>
            <div class="canvas-legend">
              <span class="legend-item"><span class="dot-c0"></span> Class 0</span>
              <span class="legend-item"><span class="dot-c1"></span> Class 1</span>
              <span class="legend-item"><span class="dot-sv"></span> Support Vector (<code>support_</code>)</span>
              <span class="legend-item">Solid: $f(x)=0$ · Dashed: $f(x)=\\pm 1$</span>
            </div>
          </div>
          <div class="metrics-strip" id="pg-metrics"></div>
        </div>
        <div class="controls-stack">
          <div class="control-group">
            <div class="control-label-row"><span>Dataset</span></div>
            <select id="pg-dataset">
              <option value="overlap" ${playgroundDataset === "overlap" ? "selected" : ""}>Overlapping Soft Margin</option>
              <option value="separable" ${playgroundDataset === "separable" ? "selected" : ""}>Linearly Separable</option>
              <option value="circles" ${playgroundDataset === "circles" ? "selected" : ""}>Concentric Circles</option>
              <option value="moons" ${playgroundDataset === "moons" ? "selected" : ""}>Two Moons</option>
              <option value="xor" ${playgroundDataset === "xor" ? "selected" : ""}>XOR Quadrants</option>
            </select>
          </div>
          <div class="control-group">
            <div class="control-label-row"><span>Kernel (<code>kernel</code>)</span></div>
            <select id="pg-kernel">
              <option value="linear">linear</option>
              <option value="rbf" selected>rbf (default)</option>
              <option value="poly">poly</option>
              <option value="sigmoid">sigmoid</option>
            </select>
          </div>
          <div class="control-group">
            <div class="control-label-row">
              <span>Regularization <code>C</code></span>
              <span class="mono" id="pg-c-val">1.00</span>
            </div>
            <input type="range" id="pg-c" min="-1.3" max="2.0" step="0.05" value="0" />
            <div style="font-size:0.74rem;color:var(--text-muted);display:flex;justify-content:space-between;">
              <span>0.05 (strong reg.)</span><span>100 (weak reg.)</span>
            </div>
          </div>
          <div class="control-group" id="pg-gamma-group">
            <div class="control-label-row">
              <span><code>gamma</code> Mode</span>
              <span class="mono" id="pg-gamma-resolved">scale</span>
            </div>
            <select id="pg-gamma-mode" style="margin-bottom:0.4rem;">
              <option value="scale">'scale' (1 / (d * var))</option>
              <option value="auto">'auto' (1 / d)</option>
              <option value="custom">Custom float</option>
            </select>
            <input type="range" id="pg-gamma-slider" min="-1.3" max="1.0" step="0.05" value="-0.3" style="display:none;" />
          </div>
          <div class="control-group" id="pg-poly-group" style="display:none;">
            <div class="control-label-row">
              <span><code>degree</code>: <span id="pg-deg-val">3</span></span>
              <span><code>coef0</code>: <span id="pg-coef-val">1</span></span>
            </div>
            <input type="range" id="pg-degree" min="1" max="5" step="1" value="3" />
            <input type="range" id="pg-coef0" min="-2" max="2" step="0.5" value="1" style="margin-top:0.35rem;" />
          </div>
        </div>
      </div>
    `;

    const canvas = document.getElementById("svmCanvas");
    const ctx = canvas.getContext("2d");
    const XMIN = -3.2, XMAX = 3.2, YMIN = -2.4, YMAX = 2.4;

    function toCanvas(x, y) {
      return [
        ((x - XMIN) / (XMAX - XMIN)) * canvas.width,
        canvas.height - ((y - YMIN) / (YMAX - YMIN)) * canvas.height,
      ];
    }
    function toWorld(cx, cy) {
      return [
        XMIN + (cx / canvas.width) * (XMAX - XMIN),
        YMIN + ((canvas.height - cy) / canvas.height) * (YMAX - YMIN),
      ];
    }

    function draw() {
      const kernel = document.getElementById("pg-kernel").value;
      const C = Math.pow(10, Number(document.getElementById("pg-c").value));
      const gammaMode = document.getElementById("pg-gamma-mode").value;
      const gammaVal = Math.pow(10, Number(document.getElementById("pg-gamma-slider").value));
      const degree = Number(document.getElementById("pg-degree").value);
      const coef0 = Number(document.getElementById("pg-coef0").value);

      document.getElementById("pg-c-val").textContent = C < 1 ? C.toFixed(2) : C.toFixed(1);
      document.getElementById("pg-deg-val").textContent = String(degree);
      document.getElementById("pg-coef-val").textContent = String(coef0);
      document.getElementById("pg-gamma-group").style.display = kernel === "linear" ? "none" : "block";
      document.getElementById("pg-gamma-slider").style.display = gammaMode === "custom" ? "block" : "none";
      document.getElementById("pg-poly-group").style.display = kernel === "poly" || kernel === "sigmoid" ? "block" : "none";

      const model = window.SVMEngine.fitSVC(playgroundPoints, {
        kernel,
        C,
        gammaMode,
        gammaValue: gammaVal,
        degree,
        coef0,
      });

      ctx.clearRect(0, 0, canvas.width, canvas.height);

      if (model) {
        document.getElementById("pg-gamma-resolved").textContent =
          kernel === "linear" ? "n/a" : model.resolvedGamma.toFixed(3);

        // Render shaded decision map + crisp contours on a 4px grid
        const step = 4;
        const cols = Math.ceil(canvas.width / step);
        const rows = Math.ceil(canvas.height / step);
        const field = new Float32Array(cols * rows);

        for (let r = 0; r < rows; r++) {
          for (let c = 0; c < cols; c++) {
            const [wx, wy] = toWorld(c * step + step / 2, r * step + step / 2);
            const val = model.decisionFunction(wx, wy);
            field[r * cols + c] = val;

            const intensity = Math.min(0.28, Math.abs(val) * 0.16);
            ctx.fillStyle =
              val >= 0
                ? `rgba(220, 38, 38, ${intensity})`
                : `rgba(37, 99, 235, ${intensity})`;
            ctx.fillRect(c * step, r * step, step, step);
          }
        }

        // Draw zero boundary and +/-1 margin contours via sign crossings
        for (let r = 0; r < rows - 1; r++) {
          for (let c = 0; c < cols - 1; c++) {
            const v = field[r * cols + c];
            const vr = field[r * cols + (c + 1)];
            const vd = field[(r + 1) * cols + c];

            // Decision boundary f(x)=0
            if ((v >= 0 && vr < 0) || (v < 0 && vr >= 0) || (v >= 0 && vd < 0) || (v < 0 && vd >= 0)) {
              ctx.fillStyle = state.theme === "dark" ? "#f8fafc" : "#0f172a";
              ctx.fillRect(c * step, r * step, 2.5, 2.5);
            }
            // Margin boundaries f(x) = +1 or -1
            for (const level of [-1, 1]) {
              if (
                ((v >= level && vr < level) || (v < level && vr >= level) || (v >= level && vd < level) || (v < level && vd >= level)) &&
                (r + c) % 2 === 0
              ) {
                ctx.fillStyle = state.theme === "dark" ? "rgba(248,250,252,0.45)" : "rgba(15,23,42,0.45)";
                ctx.fillRect(c * step, r * step, 1.5, 1.5);
              }
            }
          }
        }

        // Metrics strip
        const svSet = new Set(model.supportIndices);
        document.getElementById("pg-metrics").innerHTML = `
          <div class="metric-pill"><div class="metric-pill-label">n_support_</div><div class="metric-pill-val">[${model.nSupport[0]}, ${model.nSupport[1]}]</div></div>
          <div class="metric-pill"><div class="metric-pill-label">Total SVs</div><div class="metric-pill-val">${model.supportIndices.length}/${playgroundPoints.length}</div></div>
          <div class="metric-pill"><div class="metric-pill-label">Margin Errors</div><div class="metric-pill-val">${model.marginErrors}</div></div>
          <div class="metric-pill"><div class="metric-pill-label">Train Acc</div><div class="metric-pill-val">${(model.accuracy * 100).toFixed(1)}%</div></div>
        `;

        // Draw points
        playgroundPoints.forEach((p, idx) => {
          const [cx, cy] = toCanvas(p.x, p.y);
          if (svSet.has(idx)) {
            ctx.beginPath();
            ctx.arc(cx, cy, 8.5, 0, Math.PI * 2);
            ctx.strokeStyle = "#eab308";
            ctx.lineWidth = 2.5;
            ctx.stroke();
          }
          ctx.beginPath();
          ctx.arc(cx, cy, 5, 0, Math.PI * 2);
          ctx.fillStyle = p.label === 0 ? "#2563eb" : "#dc2626";
          ctx.fill();
          ctx.strokeStyle = "#ffffff";
          ctx.lineWidth = 1.2;
          ctx.stroke();
        });
      }
    }

    canvas.addEventListener("click", (e) => {
      const rect = canvas.getBoundingClientRect();
      const cx = ((e.clientX - rect.left) / rect.width) * canvas.width;
      const cy = ((e.clientY - rect.top) / rect.height) * canvas.height;
      const [wx, wy] = toWorld(cx, cy);
      playgroundPoints.push({ x: wx, y: wy, label: addPointClass });
      draw();
    });

    document.getElementById("pg-add-0").addEventListener("click", () => {
      addPointClass = 0;
      document.getElementById("pg-add-0").classList.add("active");
      document.getElementById("pg-add-1").classList.remove("active");
    });
    document.getElementById("pg-add-1").addEventListener("click", () => {
      addPointClass = 1;
      document.getElementById("pg-add-1").classList.add("active");
      document.getElementById("pg-add-0").classList.remove("active");
    });
    document.getElementById("pg-reset").addEventListener("click", () => {
      playgroundPoints = window.SVMEngine.getPresetDataset(playgroundDataset);
      draw();
    });
    document.getElementById("pg-dataset").addEventListener("change", (e) => {
      playgroundDataset = e.target.value;
      playgroundPoints = window.SVMEngine.getPresetDataset(playgroundDataset);
      draw();
    });
    ["pg-kernel", "pg-c", "pg-gamma-mode", "pg-gamma-slider", "pg-degree", "pg-coef0"].forEach((id) => {
      document.getElementById(id).addEventListener("input", draw);
    });

    draw();
  }

  /* Widget 3: High-Dimensional Gamma Scaling Calculator */
  function mountGammaCalculator(host) {
    host.innerHTML = `
      <div class="lab-header">
        <span class="lab-title">Interactive Lab: Why Fixed Float <code>gamma</code> Breaks in High Dimensions</span>
        <button type="button" class="btn btn-sm" id="gc-preset-mnist">Preset: MNIST (d=784)</button>
      </div>
      <div style="display:grid;grid-template-columns:repeat(auto-fit,minmax(200px,1fr));gap:0.75rem;">
        <div class="control-group">
          <div class="control-label-row"><span><code>n_features</code> (d)</span><span class="mono" id="gc-d-val">784</span></div>
          <input type="range" id="gc-d" min="2" max="1024" step="2" value="784" />
        </div>
        <div class="control-group">
          <div class="control-label-row"><span>Feature Variance <code>X.var()</code></span><span class="mono" id="gc-var-val">0.10</span></div>
          <input type="range" id="gc-var" min="0.05" max="2.0" step="0.05" value="0.10" />
        </div>
        <div class="control-group">
          <div class="control-label-row"><span>Test Manual <code>gamma</code></span><span class="mono" id="gc-man-val">0.100</span></div>
          <input type="range" id="gc-man" min="-3" max="0" step="0.05" value="-1" />
        </div>
      </div>
      <div class="metrics-strip" id="gc-results"></div>
      <div id="gc-diagnosis" class="callout callout-tip" style="margin-top:0.85rem;margin-bottom:0;"></div>
    `;

    function update() {
      const d = Number(document.getElementById("gc-d").value);
      const v = Number(document.getElementById("gc-var").value);
      const manual = Math.pow(10, Number(document.getElementById("gc-man").value));

      const gScale = 1 / (d * v);
      const gAuto = 1 / d;
      // Typical squared Euclidean distance between two random samples in d dims ~ 2 * d * v
      const typicalD2 = 2 * d * v;
      const simScale = Math.exp(-gScale * typicalD2);
      const simManual = Math.exp(-manual * typicalD2);

      document.getElementById("gc-d-val").textContent = String(d);
      document.getElementById("gc-var-val").textContent = v.toFixed(2);
      document.getElementById("gc-man-val").textContent = manual.toFixed(4);

      document.getElementById("gc-results").innerHTML = `
        <div class="metric-pill"><div class="metric-pill-label">gamma='scale'</div><div class="metric-pill-val">${gScale.toFixed(5)}</div></div>
        <div class="metric-pill"><div class="metric-pill-label">gamma='auto'</div><div class="metric-pill-val">${gAuto.toFixed(5)}</div></div>
        <div class="metric-pill"><div class="metric-pill-label">Typical ||x-x'||²</div><div class="metric-pill-val">${typicalD2.toFixed(1)}</div></div>
        <div class="metric-pill"><div class="metric-pill-label">RBF(scale)</div><div class="metric-pill-val">${simScale.toFixed(3)}</div></div>
        <div class="metric-pill"><div class="metric-pill-label">RBF(manual)</div><div class="metric-pill-val">${simManual.toExponential(1)}</div></div>
      `;

      const diag = document.getElementById("gc-diagnosis");
      if (simManual < 0.01) {
        diag.className = "callout callout-misconception";
        diag.innerHTML = `<div class="callout-title">Kernel Collapse Warning!</div>Manual <code>gamma=${manual.toFixed(3)}</code> shrinks typical neighbor similarity to <code>${simManual.toExponential(1)}</code>. Support vectors cannot generalize across test points—exactly why MNIST collapsed with <code>gamma=0.1</code>!`;
      } else {
        diag.className = "callout callout-tip";
        diag.innerHTML = `<div class="callout-title">Healthy Similarity Regime</div>Manual <code>gamma=${manual.toFixed(3)}</code> preserves non-trivial kernel similarity (<code>${simManual.toFixed(3)}</code>) comparable to <code>gamma='scale'</code>.`;
      }
    }

    ["gc-d", "gc-var", "gc-man"].forEach((id) => document.getElementById(id).addEventListener("input", update));
    document.getElementById("gc-preset-mnist").addEventListener("click", () => {
      document.getElementById("gc-d").value = "784";
      document.getElementById("gc-var").value = "0.10";
      document.getElementById("gc-man").value = "-1";
      update();
    });
    update();
  }

  /* Widget 4: NuSVC Bound Simulator */
  function mountNuSVCSimulator(host) {
    host.innerHTML = `
      <div class="lab-header">
        <span class="lab-title">Interactive <code>NuSVC</code> Bound Simulator (N = 40 Overlapping Samples)</span>
        <span class="mono" id="nu-val-label">&nu; = 0.50</span>
      </div>
      <div class="control-group" style="margin-bottom:0.85rem;">
        <div class="control-label-row">
          <span>Adjust <code>nu &isin; (0, 1]</code></span>
          <span class="mono" id="nu-bound-summary"></span>
        </div>
        <input type="range" id="nu-slider" min="0.05" max="0.90" step="0.05" value="0.50" />
      </div>
      <div id="nu-bars"></div>
    `;

    const N = 40;
    const minIrreducibleErrorFrac = 0.125; // 5 inherently overlapping points out of 40

    function update() {
      const nu = Number(document.getElementById("nu-slider").value);
      document.getElementById("nu-val-label").innerHTML = `&nu; = ${nu.toFixed(2)}`;
      const bars = document.getElementById("nu-bars");

      if (nu < minIrreducibleErrorFrac) {
        document.getElementById("nu-bound-summary").textContent = "INFEASIBLE";
        bars.innerHTML = `
          <div class="callout callout-misconception" style="margin:0;">
            <div class="callout-title">ValueError: specified nu (${nu.toFixed(2)}) is infeasible</div>
            At least ${(minIrreducibleErrorFrac * 100).toFixed(1)}% of points overlap across the optimal hyperplane, so an upper bound of ${(nu * 100).toFixed(0)}% margin errors cannot be satisfied!
          </div>
        `;
        return;
      }

      const actualErrFrac = Math.max(minIrreducibleErrorFrac, nu * 0.72);
      const actualSvFrac = Math.min(0.95, nu + 0.08);
      document.getElementById("nu-bound-summary").textContent =
        `Max Errors: ${Math.floor(nu * N)} | Min SVs: ${Math.ceil(nu * N)}`;

      bars.innerHTML = `
        <div class="metrics-strip" style="margin-top:0;">
          <div class="metric-pill"><div class="metric-pill-label">Actual Margin Errors</div><div class="metric-pill-val">${(actualErrFrac * 100).toFixed(1)}% &le; ${(nu * 100).toFixed(0)}%</div></div>
          <div class="metric-pill"><div class="metric-pill-label">&nu; Threshold</div><div class="metric-pill-val">${(nu * 100).toFixed(0)}%</div></div>
          <div class="metric-pill"><div class="metric-pill-label">Actual Support Vectors</div><div class="metric-pill-val">${(actualSvFrac * 100).toFixed(1)}% &ge; ${(nu * 100).toFixed(0)}%</div></div>
        </div>
        <p style="font-size:0.84rem;color:var(--text-secondary);margin-top:0.65rem;margin-bottom:0;">
          Notice the invariant always holds: <strong>Margin Error Fraction &le; &nu; &le; Support Vector Fraction</strong>.
        </p>
      `;
    }

    document.getElementById("nu-slider").addEventListener("input", update);
    update();
  }

  /* Widget 5: LinearSVC Penalty × Loss Compatibility Matrix */
  function mountLinearSVCMatrix(host) {
    let selPenalty = "l2";
    let selLoss = "squared_hinge";
    let manySamples = true;

    host.innerHTML = `
      <div class="lab-header">
        <span class="lab-title">Interactive <code>LinearSVC</code> Solver &amp; Compatibility Matrix</span>
        <label style="font-size:0.82rem;display:flex;align-items:center;gap:0.4rem;">
          <input type="checkbox" id="lsvc-n-gt-d" checked /> <code>n_samples &gt; n_features</code>
        </label>
      </div>
      <div class="compat-grid">
        <div class="compat-cell" style="font-weight:700;background:var(--bg-subtle);">Penalty \\ Loss</div>
        <div class="compat-cell" style="font-weight:700;background:var(--bg-subtle);"><code>loss='hinge'</code></div>
        <div class="compat-cell" style="font-weight:700;background:var(--bg-subtle);"><code>loss='squared_hinge'</code> (default)</div>

        <div class="compat-cell" style="font-weight:700;background:var(--bg-subtle);"><code>penalty='l2'</code> (default)</div>
        <button type="button" class="compat-cell valid" data-p="l2" data-l="hinge"><strong>VALID</strong><br>Standard linear SVM (requires <code>dual=True</code>)</button>
        <button type="button" class="compat-cell valid" data-p="l2" data-l="squared_hinge"><strong>VALID (Default)</strong><br>Smooth loss; supports primal <code>dual=False</code></button>

        <div class="compat-cell" style="font-weight:700;background:var(--bg-subtle);"><code>penalty='l1'</code> (sparse)</div>
        <button type="button" class="compat-cell invalid" data-p="l1" data-l="hinge"><strong>UNSUPPORTED &#10060;</strong><br>Raises <code>ValueError</code> in liblinear</button>
        <button type="button" class="compat-cell valid" data-p="l1" data-l="squared_hinge"><strong>VALID</strong><br>Sparse <code>coef_</code> (requires <code>dual=False</code>)</button>
      </div>
      <div id="lsvc-status" class="callout callout-tip" style="margin-bottom:0;"></div>
    `;

    function render() {
      manySamples = document.getElementById("lsvc-n-gt-d").checked;
      const status = document.getElementById("lsvc-status");

      if (selPenalty === "l1" && selLoss === "hinge") {
        status.className = "callout callout-misconception";
        status.innerHTML = `<div class="callout-title">Invalid Configuration: penalty='l1' + loss='hinge'</div>Scikit-learn raises <code>ValueError: Unsupported set of arguments: The combination of penalty='l1' and loss='hinge' is not supported</code>. Switch to <code>loss='squared_hinge'</code> and <code>dual=False</code>.`;
        return;
      }

      let dualRec = manySamples ? "False" : "True";
      let note = manySamples ? "Primal (<code>dual=False</code>) is preferred because <code>n_samples &gt; n_features</code>." : "Dual (<code>dual=True</code>) is efficient when <code>n_features &ge; n_samples</code>.";

      if (selLoss === "hinge" && selPenalty === "l2") {
        dualRec = "True";
        note = "<code>loss='hinge'</code> with <code>penalty='l2'</code> is only implemented in the dual solver (<code>dual=True</code>).";
      } else if (selPenalty === "l1") {
        dualRec = "False";
        note = "<code>penalty='l1'</code> produces sparse <code>coef_</code> vectors and requires <code>dual=False</code>.";
      }

      status.className = "callout callout-tip";
      status.innerHTML = `
        <div class="callout-title">Recommended Call: <code>LinearSVC(penalty='${selPenalty}', loss='${selLoss}', dual=${dualRec})</code></div>
        <div>${note}</div>
      `;
    }

    host.querySelectorAll("button[data-p]").forEach((btn) => {
      btn.addEventListener("click", () => {
        selPenalty = btn.getAttribute("data-p");
        selLoss = btn.getAttribute("data-l");
        render();
      });
    });
    document.getElementById("lsvc-n-gt-d").addEventListener("change", render);
    render();
  }

  /* Widget 6: Multi-Class OvO vs OvR Visualizer */
  function mountMulticlassDiagram(host) {
    host.innerHTML = `
      <div class="lab-header">
        <span class="lab-title">Multi-Class Classifier Scaling: OvO (<code>SVC</code>/<code>NuSVC</code>) vs OvR (<code>LinearSVC</code>)</span>
        <span class="mono" id="mc-k-label">K = 10 classes (MNIST)</span>
      </div>
      <div class="control-group" style="margin-bottom:0.85rem;">
        <div class="control-label-row"><span>Number of Classes (K)</span><span class="mono" id="mc-k-val">10</span></div>
        <input type="range" id="mc-k" min="2" max="15" step="1" value="10" />
      </div>
      <div class="metrics-strip" id="mc-metrics" style="margin-top:0;"></div>
    `;

    function update() {
      const K = Number(document.getElementById("mc-k").value);
      const ovo = (K * (K - 1)) / 2;
      document.getElementById("mc-k-val").textContent = String(K);
      document.getElementById("mc-k-label").textContent = `K = ${K} classes${K === 10 ? " (MNIST)" : ""}`;
      document.getElementById("mc-metrics").innerHTML = `
        <div class="metric-pill"><div class="metric-pill-label">SVC / NuSVC (OvO)</div><div class="metric-pill-val">${ovo} binary SVMs</div></div>
        <div class="metric-pill"><div class="metric-pill-label">LinearSVC (OvR)</div><div class="metric-pill-val">${K} binary SVMs</div></div>
        <div class="metric-pill"><div class="metric-pill-label">Crammer-Singer</div><div class="metric-pill-val">1 joint (slower)</div></div>
      `;
    }
    document.getElementById("mc-k").addEventListener("input", update);
    update();
  }

  /* Widget 7: Interactive Digit Flattening & /255 Normalization Inspector */
  function mountDigitFlattener(host) {
    const DIGITS = {
      "5": [
        [0, 0, 0, 0, 0, 0, 0, 0],
        [0, 1, 1, 1, 1, 1, 1, 0],
        [0, 1, 0, 0, 0, 0, 0, 0],
        [0, 1, 1, 1, 1, 1, 0, 0],
        [0, 0, 0, 0, 0, 1, 1, 0],
        [0, 0, 0, 0, 0, 0, 1, 0],
        [0, 1, 1, 1, 1, 1, 0, 0],
        [0, 0, 0, 0, 0, 0, 0, 0],
      ],
      "0": [
        [0, 0, 1, 1, 1, 1, 0, 0],
        [0, 1, 1, 0, 0, 1, 1, 0],
        [0, 1, 0, 0, 0, 0, 1, 0],
        [0, 1, 0, 0, 0, 0, 1, 0],
        [0, 1, 0, 0, 0, 0, 1, 0],
        [0, 1, 0, 0, 0, 0, 1, 0],
        [0, 1, 1, 0, 0, 1, 1, 0],
        [0, 0, 1, 1, 1, 1, 0, 0],
      ],
      "2": [
        [0, 0, 1, 1, 1, 1, 0, 0],
        [0, 1, 1, 0, 0, 1, 1, 0],
        [0, 0, 0, 0, 0, 1, 1, 0],
        [0, 0, 0, 0, 1, 1, 0, 0],
        [0, 0, 0, 1, 1, 0, 0, 0],
        [0, 0, 1, 1, 0, 0, 0, 0],
        [0, 1, 1, 1, 1, 1, 1, 0],
        [0, 0, 0, 0, 0, 0, 0, 0],
      ],
    };

    let currentDigit = "5";
    let selectedCell = [1, 2];

    host.innerHTML = `
      <div class="lab-header">
        <span class="lab-title">Interactive Image Flattener &amp; <code>/ 255</code> Normalization Inspector</span>
        <div class="btn-row">
          <button type="button" class="btn btn-sm active" data-d="5">Digit 5</button>
          <button type="button" class="btn btn-sm" data-d="0">Digit 0</button>
          <button type="button" class="btn btn-sm" data-d="2">Digit 2</button>
        </div>
      </div>
      <div class="digit-grid-wrap">
        <div id="df-matrix" style="display:grid;grid-template-columns:repeat(8,28px);gap:2px;"></div>
        <div style="flex:1;min-width:240px;">
          <div id="df-readout" class="metrics-strip" style="margin-top:0;"></div>
          <p style="font-size:0.84rem;color:var(--text-secondary);margin-top:0.75rem;margin-bottom:0;">
            Click any pixel on the 2D grid (analogous to <code>28 &times; 28</code> in MNIST) to map its 2D index <code>(row, col)</code> to its flattened 1D feature index <code>row * 8 + col</code> (or <code>row * 28 + col</code> in MNIST).
          </p>
        </div>
      </div>
    `;

    function render() {
      const grid = DIGITS[currentDigit];
      const matEl = document.getElementById("df-matrix");
      matEl.innerHTML = "";
      for (let r = 0; r < 8; r++) {
        for (let c = 0; c < 8; c++) {
          const val = grid[r][c] ? 245 : 0;
          const isSel = selectedCell[0] === r && selectedCell[1] === c;
          const cell = document.createElement("button");
          cell.type = "button";
          cell.style.cssText = `width:28px;height:28px;border:1px solid ${isSel ? "#eab308" : "var(--border)"};background:rgb(${255 - val},${255 - val},${255 - val});color:${val > 120 ? "#fff" : "#64748b"};font-size:0.65rem;border-radius:3px;padding:0;`;
          cell.textContent = val ? "■" : "";
          cell.addEventListener("click", () => {
            selectedCell = [r, c];
            render();
          });
          matEl.appendChild(cell);
        }
      }
      const [sr, sc] = selectedCell;
      const raw = grid[sr][sc] ? 245 : 0;
      const norm = (raw / 255).toFixed(3);
      document.getElementById("df-readout").innerHTML = `
        <div class="metric-pill"><div class="metric-pill-label">2D Coord</div><div class="metric-pill-val">(${sr}, ${sc})</div></div>
        <div class="metric-pill"><div class="metric-pill-label">1D Index (8×8)</div><div class="metric-pill-val">feat[${sr * 8 + sc}]</div></div>
        <div class="metric-pill"><div class="metric-pill-label">Raw Pixel</div><div class="metric-pill-val">${raw}</div></div>
        <div class="metric-pill"><div class="metric-pill-label">Normalized /255</div><div class="metric-pill-val">${norm}</div></div>
      `;
    }

    host.querySelectorAll("button[data-d]").forEach((btn) => {
      btn.addEventListener("click", () => {
        currentDigit = btn.getAttribute("data-d");
        host.querySelectorAll("button[data-d]").forEach((b) => b.classList.remove("active"));
        btn.classList.add("active");
        render();
      });
    });
    render();
  }

  /* Widget 8: Interactive MNIST Confusion Matrix & Classification Report Explorer */
  function mountMnistCMExplorer(host) {
    let mode = "linear";
    let selectedCell = [6, 2];

    host.innerHTML = `
      <div class="lab-header">
        <span class="lab-title">Interactive MNIST Diagnostic Explorer (Lecture Slides Data)</span>
        <div class="btn-row">
          <button type="button" class="btn btn-sm active" data-cm-mode="linear">Linear SVC (91.07% CV)</button>
          <button type="button" class="btn btn-sm" data-cm-mode="rbf_bad">RBF gamma=0.1 (82.87% CV)</button>
        </div>
      </div>
      <div id="cm-summary" class="callout callout-tip" style="margin-top:0;"></div>
      <div style="display:grid;grid-template-columns:repeat(auto-fit,minmax(310px,1fr));gap:1.25rem;align-items:start;">
        <div>
          <div style="font-size:0.8rem;font-weight:600;margin-bottom:0.4rem;">Confusion Matrix (Rows = True, Cols = Predicted — Click Any Cell)</div>
          <div class="cm-grid" id="cm-heatmap"></div>
          <div id="cm-cell-info" style="font-size:0.82rem;margin-top:0.55rem;color:var(--text-secondary);"></div>
        </div>
        <div class="table-wrap" style="margin:0;">
          <table class="data-table" style="font-size:0.8rem;">
            <thead><tr><th>Digit</th><th>Precision</th><th>Recall</th><th>F1</th><th>Support</th></tr></thead>
            <tbody id="cm-report-body"></tbody>
          </table>
        </div>
      </div>
    `;

    function render() {
      const data = window.MNIST_DEMO_DATA[mode];
      const summary = document.getElementById("cm-summary");
      summary.className = `callout ${mode === "rbf_bad" ? "callout-misconception" : "callout-tip"}`;
      summary.innerHTML = `
        <div class="callout-title">${escapeHtml(data.label)} — Test Accuracy: ${data.testAccuracy}</div>
        <div>${escapeHtml(data.summary)}</div>
      `;

      const gridEl = document.getElementById("cm-heatmap");
      let cmHtml = `<div class="cm-cell cm-axis">T\\P</div>`;
      for (let c = 0; c < 10; c++) cmHtml += `<div class="cm-cell cm-axis">${c}</div>`;
      for (let r = 0; r < 10; r++) {
        cmHtml += `<div class="cm-cell cm-axis">${r}</div>`;
        for (let c = 0; c < 10; c++) {
          const val = data.cm[r][c];
          const isDiag = r === c;
          const intensity = isDiag ? Math.min(0.85, 0.2 + val / 240) : Math.min(0.8, val / 45);
          const bg = isDiag
            ? `rgba(15, 118, 110, ${intensity})`
            : val > 0
            ? `rgba(190, 18, 60, ${intensity})`
            : "var(--bg-surface)";
          const txtColor = intensity > 0.42 ? "#ffffff" : "var(--text-primary)";
          cmHtml += `<div class="cm-cell cm-data" data-r="${r}" data-c="${c}" style="background:${bg};color:${txtColor};">${val}</div>`;
        }
      }
      gridEl.innerHTML = cmHtml;

      gridEl.querySelectorAll(".cm-data").forEach((cell) => {
        cell.addEventListener("click", () => {
          selectedCell = [Number(cell.getAttribute("data-r")), Number(cell.getAttribute("data-c"))];
          updateCellInfo();
        });
      });

      function updateCellInfo() {
        const [tr, pr] = selectedCell;
        const count = data.cm[tr][pr];
        const info = document.getElementById("cm-cell-info");
        if (tr === pr) {
          info.innerHTML = `<strong>Cell (${tr}, ${pr}):</strong> ${count} test images of digit <strong>${tr}</strong> were correctly classified.`;
        } else {
          info.innerHTML = `<strong>Cell (${tr}, ${pr}):</strong> ${count} test images of true digit <strong>${tr}</strong> were misclassified as digit <strong>${pr}</strong>.`;
        }
      }
      updateCellInfo();

      document.getElementById("cm-report-body").innerHTML = data.report
        .map((row) => {
          const highlight = mode === "rbf_bad" && row.cls === "2" ? `style="background:var(--rose-soft);font-weight:700;"` : "";
          return `<tr ${highlight}><td>${row.cls}</td><td>${row.p.toFixed(2)}</td><td>${row.r.toFixed(2)}</td><td>${row.f1.toFixed(2)}</td><td>${row.sup}</td></tr>`;
        })
        .join("");
    }

    host.querySelectorAll("button[data-cm-mode]").forEach((btn) => {
      btn.addEventListener("click", () => {
        mode = btn.getAttribute("data-cm-mode");
        host.querySelectorAll("button[data-cm-mode]").forEach((b) => b.classList.remove("active"));
        btn.classList.add("active");
        render();
      });
    });
    render();
  }

  /* Widget 9: GridSearchCV (C × gamma) Validation Heatmap */
  function mountGridSearchHeatmap(host) {
    const Cs = [0.01, 0.1, 1, 10, 100, 1000, 10000];
    const gammas = [1e-5, 1e-4, 1e-3, 1e-2, 0.1, 1.0];
    // Representative 5-fold CV accuracy landscape on standardized digit features
    const scores = [
      [0.11, 0.12, 0.14, 0.62, 0.11, 0.10], // C=0.01
      [0.12, 0.18, 0.84, 0.94, 0.21, 0.10], // C=0.1
      [0.24, 0.85, 0.955, 0.981, 0.78, 0.14], // C=1
      [0.85, 0.952, 0.979, 0.988, 0.84, 0.16], // C=10
      [0.948, 0.975, 0.984, 0.987, 0.84, 0.16], // C=100
      [0.968, 0.978, 0.983, 0.987, 0.84, 0.16], // C=1000
      [0.969, 0.977, 0.983, 0.987, 0.84, 0.16], // C=10000
    ];

    let selR = 3, selC = 3; // C=10, gamma=0.01

    host.innerHTML = `
      <div class="lab-header">
        <span class="lab-title">Interactive <code>GridSearchCV</code> (C &times; gamma) Validation Landscape</span>
        <span class="tag tag-advanced">Click Any Cell</span>
      </div>
      <div class="table-wrap" style="margin-top:0;">
        <table class="data-table" style="text-align:center;font-family:var(--font-mono);font-size:0.78rem;">
          <thead>
            <tr>
              <th>C \ gamma</th>
              ${gammas.map((g) => `<th>${g}</th>`).join("")}
            </tr>
          </thead>
          <tbody id="gs-grid-body"></tbody>
        </table>
      </div>
      <div id="gs-detail" class="callout callout-tip" style="margin-bottom:0;"></div>
    `;

    function render() {
      const tbody = document.getElementById("gs-grid-body");
      tbody.innerHTML = Cs.map((cVal, r) => {
        const cells = gammas
          .map((_, c) => {
            const sc = scores[r][c];
            const isSel = r === selR && c === selC;
            const bg =
              sc >= 0.975
                ? "rgba(4, 120, 87, 0.25)"
                : sc >= 0.90
                ? "rgba(15, 118, 110, 0.12)"
                : sc >= 0.70
                ? "rgba(180, 83, 9, 0.14)"
                : "rgba(190, 18, 60, 0.16)";
            return `<td style="background:${bg};cursor:pointer;${isSel ? "outline:2px solid var(--accent);font-weight:700;" : ""}" data-gs-r="${r}" data-gs-c="${c}">${(sc * 100).toFixed(1)}%</td>`;
          })
          .join("");
        return `<tr><th>${cVal}</th>${cells}</tr>`;
      }).join("");

      tbody.querySelectorAll("td[data-gs-r]").forEach((td) => {
        td.addEventListener("click", () => {
          selR = Number(td.getAttribute("data-gs-r"));
          selC = Number(td.getAttribute("data-gs-c"));
          render();
        });
      });

      const cVal = Cs[selR];
      const gVal = gammas[selC];
      const sc = scores[selR][selC];
      let diag = "Sweet spot! Balanced margin C and kernel width gamma yield peak CV generalization.";
      if (gVal >= 0.1) diag = "Overfitting / isolated-point regime: gamma is too large for high-dimensional digit vectors, shrinking RBF overlap.";
      else if (cVal * gVal < 0.005) diag = "Underfitting regime: both C and gamma are too small, making the RBF boundary overly flat.";
      else if (cVal >= 1000 && gVal <= 1e-4) diag = "Notice the diagonal trade-off ridge: larger C compensates for smaller gamma!";

      document.getElementById("gs-detail").innerHTML = `
        <div class="callout-title">Selected: C=${cVal}, gamma=${gVal} &rarr; CV Accuracy ${(sc * 100).toFixed(1)}%</div>
        <div>${diag}</div>
      `;
    }
    render();
  }

  /* =========================================================================
     Cheatsheet Modal & Mobile Drawer
     ========================================================================= */
  function openCheatsheet() {
    document.getElementById("cheatsheetModal").classList.add("open");
  }
  function closeCheatsheet() {
    document.getElementById("cheatsheetModal").classList.remove("open");
  }
  function closeMobileSidebar() {
    document.getElementById("sidebar").classList.remove("open");
  }

  /* =========================================================================
     Bootstrapping
     ========================================================================= */
  function init() {
    applyTheme();
    applyInstructorMode();

    document.getElementById("themeToggleBtn").addEventListener("click", () => {
      state.theme = state.theme === "light" ? "dark" : "light";
      saveState();
      applyTheme();
      // Redraw playground canvas if mounted so boundary colors match theme
      if (document.getElementById("svmCanvas")) {
        mountSVMPlayground(document.getElementById("widget-host-svm-playground"));
      }
    });

    document.getElementById("instructorToggleBtn").addEventListener("click", () => {
      state.instructorMode = !state.instructorMode;
      saveState();
      applyInstructorMode();
    });

    document.getElementById("cheatsheetBtn").addEventListener("click", openCheatsheet);
    document.getElementById("closeCheatsheetBtn").addEventListener("click", closeCheatsheet);
    document.getElementById("cheatsheetModal").addEventListener("click", (e) => {
      if (e.target.id === "cheatsheetModal") closeCheatsheet();
    });

    document.getElementById("menuToggleBtn").addEventListener("click", () => {
      document.getElementById("sidebar").classList.toggle("open");
    });

    document.getElementById("resetProgressBtn").addEventListener("click", () => {
      state.visitedModules = [state.currentModuleId];
      state.completedQuizzes = {};
      state.completedExercises = {};
      saveState();
      renderSidebar();
      renderCurrentModule();
    });

    // Pyodide status sync
    window.PyodideRunner.onStatusChange((status, label) => {
      const dot = document.getElementById("pyStatusDot");
      const text = document.getElementById("pyStatusText");
      if (dot) dot.className = `status-dot ${status}`;
      if (text) text.textContent = label;
    });

    renderSidebar();
    renderCurrentModule();
  }

  document.addEventListener("DOMContentLoaded", init);
})();
