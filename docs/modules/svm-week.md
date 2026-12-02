# Week: Support Vector Machines in scikit-learn (Interactive Module)

An interactive, hands-on learning module designed for live classroom instruction and self-paced student practice, covering **SVM fundamentals, `SVC` / `NuSVC` / `LinearSVC`, kernels & `gamma`, multi-class strategies, the MNIST digit classification case study, and `GridSearchCV` hyperparameter tuning**.

<div class="grid-cards">
  <div class="card">
    <h3>🚀 Launch Interactive Learning Module</h3>
    <p>Includes a live 2D SMO decision-boundary playground, interactive MNIST confusion matrix explorer, instructor discussion prompts, knowledge-check quizzes, and in-browser executable Python + scikit-learn coding labs.</p>
    <p><a href="../svm-classification/index.html"><strong>Open Interactive SVM Module &rarr;</strong></a></p>
  </div>
</div>

## What's Inside the 6 Modules

1. **SVM Fundamentals & Estimator Taxonomy** — `X` / `y` shapes, `SVC` vs `NuSVC` vs `LinearSVC` (`libsvm` vs `liblinear`), scenario selector.
2. **Margins, Regularization (`C`) & Support Vectors** — Inverse regularization, live 2D canvas playground, `support_`, `support_vectors_`, `n_support_`.
3. **The Kernel Trick, `gamma`, `degree` & `coef0`** — `linear`, `poly`, `rbf`, `sigmoid`, `precomputed`/callable, `gamma='scale'` vs `'auto'` dimensionality lab.
4. **`NuSVC`, `LinearSVC` Solvers & Multi-Class Strategies** — $\nu$ error/SV bounds, `l1`/`l2` & `hinge`/`squared_hinge` compatibility matrix, `dual=False`, OvO vs OvR.
5. **Case Study: Linear vs RBF SVC on MNIST Digits** — `28×28` flattening, `/255` normalization, `MinMaxScaler` Pipeline, and diagnosing why `gamma=0.1` collapsed into digit `2`.
6. **Hyperparameter Tuning with `GridSearchCV` & Leak-Free Pipelines** — `np.logspace` grids, `StratifiedShuffleSplit`, interactive CV heatmap, and leak-free `Pipeline` lab on `load_digits`.
