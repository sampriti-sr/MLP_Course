/**
 * pyodide-runner.js
 * Lazy-loaded in-browser Python + scikit-learn runtime powered by Pyodide.
 * Zero backend required; works directly on GitHub Pages.
 */

window.PyodideRunner = (function () {
  "use strict";

  const PYODIDE_CDN = "https://cdn.jsdelivr.net/pyodide/v0.26.4/full/pyodide.js";
  let pyodideInstance = null;
  let loadPromise = null;
  const listeners = new Set();

  function notify(state, label) {
    listeners.forEach((fn) => fn(state, label));
  }

  function onStatusChange(fn) {
    listeners.add(fn);
  }

  function loadScript(src) {
    return new Promise((resolve, reject) => {
      if (typeof window.loadPyodide === "function") {
        resolve();
        return;
      }
      const script = document.createElement("script");
      script.src = src;
      script.async = true;
      script.onload = () => resolve();
      script.onerror = () =>
        reject(new Error("Unable to load Pyodide from CDN. Check your internet connection or run the code in Google Colab / Jupyter."));
      document.head.appendChild(script);
    });
  }

  async function ensureReady() {
    if (pyodideInstance) return pyodideInstance;
    if (loadPromise) return loadPromise;

    loadPromise = (async () => {
      try {
        notify("loading", "Loading Python...");
        await loadScript(PYODIDE_CDN);
        const py = await window.loadPyodide();
        notify("loading", "Loading scikit-learn...");
        await py.loadPackage(["numpy", "scikit-learn"]);
        // Setup stdout/stderr capture helper once
        await py.runPythonAsync(`
import sys, io, warnings
warnings.filterwarnings("ignore")
`);
        pyodideInstance = py;
        notify("ready", "Python + sklearn ready");
        return pyodideInstance;
      } catch (err) {
        loadPromise = null;
        notify("error", "Python offline");
        throw err;
      }
    })();

    return loadPromise;
  }

  /**
   * Executes user Python code and optional hidden verification checks.
   * Returns { ok, output, passedTests, error }
   */
  async function runCode(code, testCode) {
    if (!code || !code.trim()) {
      return {
        ok: false,
        output: "Input validation error: Editor is empty. Write Python code before running.",
        passedTests: false,
      };
    }

    const py = await ensureReady();

    // Isolate namespace per run so exercises don't leak stale variables
    const wrapped = `
import sys, io, traceback
_buf = io.StringIO()
_old_out, _old_err = sys.stdout, sys.stderr
sys.stdout = _buf
sys.stderr = _buf
_ns = {}
_ok = True
_test_passed = None
try:
    exec(${JSON.stringify(code)}, _ns)
    ${
      testCode
        ? `exec(${JSON.stringify(testCode)}, _ns)\n    _test_passed = True`
        : ""
    }
except Exception:
    _ok = False
    traceback.print_exc()
finally:
    sys.stdout = _old_out
    sys.stderr = _old_err
(_ok, _buf.getvalue(), _test_passed)
`;

    const result = await py.runPythonAsync(wrapped);
    const jsRes = result.toJs();
    result.destroy();
    return {
      ok: Boolean(jsRes[0]),
      output: jsRes[1] || "(Executed with no printed output)",
      passedTests: jsRes[2] === true,
    };
  }

  return {
    ensureReady,
    runCode,
    onStatusChange,
  };
})();
