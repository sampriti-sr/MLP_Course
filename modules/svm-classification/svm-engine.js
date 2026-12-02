/**
 * svm-engine.js
 * Pure JavaScript 2D Support Vector Machine Dual Solver (Simplified SMO)
 * Supports Linear, RBF, Polynomial, and Sigmoid kernels with exact
 * scikit-learn gamma ('scale', 'auto', float), degree, coef0, and C.
 */

window.SVMEngine = (function () {
  "use strict";

  // Deterministic PRNG for clean preset datasets
  function mulberry32(seed) {
    return function () {
      let t = (seed += 0x6d2b79f5);
      t = Math.imul(t ^ (t >>> 15), t | 1);
      t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
      return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
    };
  }

  function gaussianNoise(rng, std) {
    const u1 = Math.max(1e-7, rng());
    const u2 = rng();
    return std * Math.sqrt(-2.0 * Math.log(u1)) * Math.cos(2.0 * Math.PI * u2);
  }

  function getPresetDataset(name) {
    const rng = mulberry32(42);
    const pts = [];

    if (name === "separable") {
      for (let i = 0; i < 14; i++) {
        pts.push({
          x: -1.6 + gaussianNoise(rng, 0.55),
          y: -1.2 + gaussianNoise(rng, 0.55),
          label: 0,
        });
        pts.push({
          x: 1.5 + gaussianNoise(rng, 0.55),
          y: 1.3 + gaussianNoise(rng, 0.55),
          label: 1,
        });
      }
    } else if (name === "overlap") {
      for (let i = 0; i < 16; i++) {
        pts.push({
          x: -0.9 + gaussianNoise(rng, 0.85),
          y: -0.6 + gaussianNoise(rng, 0.85),
          label: 0,
        });
        pts.push({
          x: 0.9 + gaussianNoise(rng, 0.85),
          y: 0.6 + gaussianNoise(rng, 0.85),
          label: 1,
        });
      }
      // Two clear soft-margin boundary / outlier points
      pts.push({ x: 0.55, y: 0.35, label: 0 });
      pts.push({ x: -0.45, y: -0.25, label: 1 });
    } else if (name === "circles") {
      for (let i = 0; i < 18; i++) {
        const a = (i / 18) * Math.PI * 2 + gaussianNoise(rng, 0.12);
        const r = 0.75 + gaussianNoise(rng, 0.14);
        pts.push({ x: r * Math.cos(a), y: r * Math.sin(a), label: 0 });
      }
      for (let i = 0; i < 22; i++) {
        const a = (i / 22) * Math.PI * 2 + gaussianNoise(rng, 0.1);
        const r = 2.1 + gaussianNoise(rng, 0.18);
        pts.push({ x: r * Math.cos(a), y: r * Math.sin(a), label: 1 });
      }
    } else if (name === "moons") {
      for (let i = 0; i < 18; i++) {
        const a = (i / 17) * Math.PI;
        pts.push({
          x: 1.3 * Math.cos(a) - 0.55 + gaussianNoise(rng, 0.16),
          y: 1.3 * Math.sin(a) - 0.35 + gaussianNoise(rng, 0.16),
          label: 0,
        });
      }
      for (let i = 0; i < 18; i++) {
        const a = (i / 17) * Math.PI;
        pts.push({
          x: 0.55 - 1.3 * Math.cos(a) + gaussianNoise(rng, 0.16),
          y: 0.35 - 1.3 * Math.sin(a) + gaussianNoise(rng, 0.16),
          label: 1,
        });
      }
    } else if (name === "xor") {
      const centers = [
        [-1.3, -1.3, 0],
        [1.3, 1.3, 0],
        [-1.3, 1.3, 1],
        [1.3, -1.3, 1],
      ];
      centers.forEach(([cx, cy, lbl]) => {
        for (let i = 0; i < 8; i++) {
          pts.push({
            x: cx + gaussianNoise(rng, 0.42),
            y: cy + gaussianNoise(rng, 0.42),
            label: lbl,
          });
        }
      });
    }
    return pts;
  }

  /**
   * Computes dataset variance across all entries of X (matching numpy X.var() used by sklearn gamma='scale')
   */
  function computeXVariance(points) {
    if (!points.length) return 1.0;
    const n = points.length * 2;
    let sum = 0;
    for (const p of points) {
      sum += p.x + p.y;
    }
    const mean = sum / n;
    let sq = 0;
    for (const p of points) {
      sq += (p.x - mean) ** 2 + (p.y - mean) ** 2;
    }
    return Math.max(1e-8, sq / n);
  }

  function resolveGamma(points, gammaMode, gammaValue) {
    const nFeatures = 2;
    if (gammaMode === "scale") {
      return 1.0 / (nFeatures * computeXVariance(points));
    }
    if (gammaMode === "auto") {
      return 1.0 / nFeatures;
    }
    return Math.max(1e-4, Number(gammaValue) || 0.5);
  }

  function kernelFn(p1, p2, opts) {
    const dot = p1.x * p2.x + p1.y * p2.y;
    switch (opts.kernel) {
      case "linear":
        return dot;
      case "rbf": {
        const dx = p1.x - p2.x;
        const dy = p1.y - p2.y;
        return Math.exp(-opts.resolvedGamma * (dx * dx + dy * dy));
      }
      case "poly":
        return Math.pow(opts.resolvedGamma * dot + opts.coef0, opts.degree);
      case "sigmoid":
        return Math.tanh(opts.resolvedGamma * dot + opts.coef0);
      default:
        return dot;
    }
  }

  /**
   * Trains a 2D binary SVM using Simplified SMO.
   * Class 0 -> y = -1, Class 1 -> y = +1.
   */
  function fitSVC(points, config) {
    const n = points.length;
    if (n < 2) return null;

    const has0 = points.some((p) => p.label === 0);
    const has1 = points.some((p) => p.label === 1);
    if (!has0 || !has1) return null;

    const C = Math.max(0.01, Number(config.C) || 1.0);
    const resolvedGamma = resolveGamma(points, config.gammaMode, config.gammaValue);
    const opts = {
      kernel: config.kernel || "rbf",
      resolvedGamma,
      degree: Math.max(1, Math.round(Number(config.degree) || 3)),
      coef0: Number(config.coef0) || 0,
    };

    const y = points.map((p) => (p.label === 1 ? 1 : -1));
    const alphas = new Float64Array(n);
    let b = 0;

    // Precompute Gram matrix K[i][j]
    const K = Array.from({ length: n }, () => new Float64Array(n));
    for (let i = 0; i < n; i++) {
      for (let j = i; j < n; j++) {
        const val = kernelFn(points[i], points[j], opts);
        K[i][j] = val;
        K[j][i] = val;
      }
    }

    const tol = 1e-3;
    const maxPasses = 45;
    let passes = 0;
    let totalIters = 0;
    const maxTotalIters = 1800;

    function rawPredictIdx(idx) {
      let s = b;
      for (let j = 0; j < n; j++) {
        if (alphas[j] > 0) {
          s += alphas[j] * y[j] * K[j][idx];
        }
      }
      return s;
    }

    const rng = mulberry32(1234);

    while (passes < maxPasses && totalIters < maxTotalIters) {
      let numChanged = 0;
      totalIters++;

      for (let i = 0; i < n; i++) {
        const Ei = rawPredictIdx(i) - y[i];
        if ((y[i] * Ei < -tol && alphas[i] < C) || (y[i] * Ei > tol && alphas[i] > 0)) {
          // Pick j != i
          let j = Math.floor(rng() * (n - 1));
          if (j >= i) j++;

          const Ej = rawPredictIdx(j) - y[j];
          const aiOld = alphas[i];
          const ajOld = alphas[j];

          let L, H;
          if (y[i] !== y[j]) {
            L = Math.max(0, ajOld - aiOld);
            H = Math.min(C, C + ajOld - aiOld);
          } else {
            L = Math.max(0, aiOld + ajOld - C);
            H = Math.min(C, aiOld + ajOld);
          }
          if (Math.abs(L - H) < 1e-8) continue;

          const eta = 2 * K[i][j] - K[i][i] - K[j][j];
          if (eta >= -1e-9) continue;

          let ajNew = ajOld - (y[j] * (Ei - Ej)) / eta;
          if (ajNew > H) ajNew = H;
          else if (ajNew < L) ajNew = L;

          if (Math.abs(ajNew - ajOld) < 1e-5) continue;

          const aiNew = aiOld + y[i] * y[j] * (ajOld - ajNew);

          const b1 =
            b -
            Ei -
            y[i] * (aiNew - aiOld) * K[i][i] -
            y[j] * (ajNew - ajOld) * K[i][j];
          const b2 =
            b -
            Ej -
            y[i] * (aiNew - aiOld) * K[i][j] -
            y[j] * (ajNew - ajOld) * K[j][j];

          if (aiNew > 0 && aiNew < C) b = b1;
          else if (ajNew > 0 && ajNew < C) b = b2;
          else b = 0.5 * (b1 + b2);

          alphas[i] = aiNew;
          alphas[j] = ajNew;
          numChanged++;
        }
      }
      passes = numChanged === 0 ? passes + 1 : 0;
    }

    const svThreshold = Math.max(1e-4, C * 1e-4);
    const supportIndices = [];
    let nSupport0 = 0;
    let nSupport1 = 0;
    let marginErrors = 0;
    let correct = 0;

    for (let i = 0; i < n; i++) {
      if (alphas[i] > svThreshold) {
        supportIndices.push(i);
        if (points[i].label === 0) nSupport0++;
        else nSupport1++;
      }
      const f = rawPredictIdx(i);
      const pred = f >= 0 ? 1 : 0;
      if (pred === points[i].label) correct++;
      if (y[i] * f < 1 - 1e-3) marginErrors++;
    }

    function decisionFunction(xVal, yVal) {
      const q = { x: xVal, y: yVal };
      let s = b;
      for (let idx = 0; idx < supportIndices.length; idx++) {
        const i = supportIndices[idx];
        s += alphas[i] * y[i] * kernelFn(points[i], q, opts);
      }
      return s;
    }

    let wNorm = null;
    if (opts.kernel === "linear") {
      let wx = 0;
      let wy = 0;
      for (const i of supportIndices) {
        wx += alphas[i] * y[i] * points[i].x;
        wy += alphas[i] * y[i] * points[i].y;
      }
      wNorm = Math.hypot(wx, wy);
    }

    return {
      supportIndices,
      nSupport: [nSupport0, nSupport1],
      marginErrors,
      marginErrorFraction: marginErrors / n,
      svFraction: supportIndices.length / n,
      accuracy: correct / n,
      resolvedGamma,
      marginWidth: wNorm && wNorm > 1e-6 ? 2 / wNorm : null,
      b,
      alphas,
      decisionFunction,
    };
  }

  return {
    getPresetDataset,
    fitSVC,
    computeXVariance,
  };
})();
