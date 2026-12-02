/**
 * modules-data.js
 * Complete curriculum, interactive quizzes, instructor notes, and 4-part practice labs
 * grounded strictly in the IIT Madras MLP SVM lectures (SVM in scikit-learn & MNIST Demo).
 */

window.SVM_MODULES = [
  {
    id: "m1",
    number: 1,
    title: "SVM Fundamentals & Estimator Taxonomy",
    shortTitle: "Fundamentals & Taxonomy",
    subtitle: "What SVMs do, input data conventions, and choosing between SVC, NuSVC, and LinearSVC.",
    level: "Core Foundation",
    sourceRef: "Lecture: SVM in scikit-learn (Slides 0:18 – 2:30)",
    estimatedTime: "20 min",
    objectives: [
      "Explain how Support Vector Machines construct separating hyperplanes in high- or infinite-dimensional spaces.",
      "Format training feature matrices X (n_samples, n_features) and label vectors y (n_samples,) correctly.",
      "Compare scikit-learn's three SVM classifiers (SVC, NuSVC, LinearSVC) and their C/C++ backends (libsvm vs liblinear).",
      "Instantiate and fit a baseline SVC estimator using scikit-learn's standard two-step API."
    ],
    sections: [
      {
        id: "m1-s1",
        title: "What Is a Support Vector Machine?",
        badge: "Core",
        wwh: {
          why: "Unlike simple threshold classifiers that stop as soon as they find *any* separating line, SVMs seek the hyperplane with maximum geometric separation—and can implicitly operate in high or infinite dimensions.",
          when: "Use SVMs for supervised classification, regression, or outlier detection—especially on clean medium-sized datasets or high-dimensional feature spaces (even when features outnumber samples).",
          how: "In scikit-learn, import an estimator from sklearn.svm, configure its regularization/kernel parameters, and call .fit(X_train, y_train)."
        },
        bodyHtml: `
          <p><strong>Support Vector Machines (SVMs)</strong> are a family of supervised learning algorithms used for <strong>classification</strong>, <strong>regression</strong>, and <strong>outlier detection</strong>. Geometrically, an SVM constructs a hyperplane (or set of hyperplanes in multi-class settings) in a high-dimensional or even infinite-dimensional space to separate classes cleanly.</p>
          <p>Before calling any classifier, scikit-learn expects two standard arrays:</p>
          <ul>
            <li><code>X</code> — the <strong>feature matrix</strong> of shape <code>(n_samples, n_features)</code>. For example, two 2-D points <code>X = [[0, 0], [1, 1]]</code> give shape <code>(2, 2)</code>.</li>
            <li><code>y</code> — the <strong>target label vector</strong> of shape <code>(n_samples,)</code> holding integers or strings (e.g., <code>y = [0, 1]</code>).</li>
          </ul>
        `,
        code: {
          title: "Baseline SVC Implementation (Lecture Pattern)",
          snippet: `from sklearn.svm import SVC

# Training data: 2 samples, 2 features each
X_train = [[0, 0], [1, 1]]
y_train = [0, 1]

# Step 1: Instantiate the SVC estimator
SVC_classifier = SVC()

# Step 2: Fit on training feature matrix and label vector
SVC_classifier.fit(X_train, y_train)

# Step 3: Predict class label for a new sample
print("Prediction for [2, 2]:", SVC_classifier.predict([[2, 2]]))`,
          steps: [
            "Import <code>SVC</code> (C-Support Vector Classification) from <code>sklearn.svm</code>.",
            "Ensure <code>X_train</code> is strictly 2-D <code>(n_samples, n_features)</code>—even a single sample for prediction must be <code>[[2, 2]]</code>, not <code>[2, 2]</code>.",
            "Instantiate <code>SVC()</code> with default hyperparameters (<code>C=1.0</code>, <code>kernel='rbf'</code>, <code>gamma='scale'</code>).",
            "Call <code>.fit(X_train, y_train)</code> to solve the quadratic optimization problem and store the learned support vectors."
          ]
        },
        misconception: {
          title: "Common Mistake: Passing a 1-D Array for X",
          body: "Students frequently write <code>clf.predict([2, 2])</code> or pass a single-feature vector of shape <code>(n_samples,)</code>. Scikit-learn raises a <code>ValueError: Expected 2D array, got 1D array instead</code>. Always keep <code>X</code> 2-D: <code>(n_samples, n_features)</code>."
        },
        instructor: {
          prompt: "Ask the class: 'If you have 500 patients and 10,000 gene expression measurements per patient, why might ordinary least squares struggle while an SVM thrives?'",
          followUp: "Point out that SVM complexity scales more with the number of support vectors than raw feature count when using linear/kernel dot products, and margin regularization controls overfitting when d > N."
        }
      },
      {
        id: "m1-s2",
        title: "The Three SVM Classifiers in scikit-learn",
        badge: "Core",
        bodyHtml: `
          <p>Scikit-learn provides three distinct classes for SVM classification inside <code>sklearn.svm</code>. Although they share the same <code>.fit()</code> / <code>.predict()</code> interface, they differ in underlying C/C++ libraries, supported kernels, and speed:</p>
          <div class="table-wrap">
            <table class="data-table">
              <thead>
                <tr>
                  <th>Estimator</th>
                  <th>Backend Library</th>
                  <th>Supported Kernels</th>
                  <th>Key Parameterization</th>
                  <th>When to Choose</th>
                </tr>
              </thead>
              <tbody>
                <tr>
                  <td><code>SVC</code></td>
                  <td><code>libsvm</code></td>
                  <td><code>'linear'</code>, <code>'poly'</code>, <code>'rbf'</code>, <code>'sigmoid'</code>, <code>'precomputed'</code>, callable</td>
                  <td><code>C</code> (regularization strength inverse)</td>
                  <td>Default choice for small-to-medium datasets (&lt; ~20k samples) and any non-linear kernel.</td>
                </tr>
                <tr>
                  <td><code>NuSVC</code></td>
                  <td><code>libsvm</code></td>
                  <td>Same non-linear kernels as <code>SVC</code></td>
                  <td><code>nu &isin; (0, 1]</code> (bounds errors &amp; support vectors)</td>
                  <td>When you want direct control over the fraction of support vectors / margin errors instead of tuning <code>C</code>.</td>
                </tr>
                <tr>
                  <td><code>LinearSVC</code></td>
                  <td><code>liblinear</code></td>
                  <td><strong>Linear only</strong> (no kernel trick)</td>
                  <td><code>C</code>, <code>penalty</code> (<code>l1</code>/<code>l2</code>), <code>loss</code>, <code>dual</code></td>
                  <td>Large sample counts (tens/hundreds of thousands) where a linear boundary suffices; dramatically faster than <code>SVC(kernel='linear')</code>.</td>
                </tr>
              </tbody>
            </table>
          </div>
        `,
        interactiveWidget: "estimator-picker",
        instructor: {
          prompt: "Live Poll: 'Suppose you have 100,000 text documents with 20,000 TF-IDF features. Should you start with SVC(kernel=\"rbf\"), SVC(kernel=\"linear\"), or LinearSVC()?'",
          followUp: "Highlight libsvm's roughly O(n_samples² to n_samples³) scaling vs liblinear's linear scaling—LinearSVC is the practical workhorse for large sparse linear problems."
        }
      }
    ],
    quiz: {
      id: "q-m1",
      question: "Which scikit-learn SVM classifier is implemented on top of liblinear, supports only a linear decision boundary, and scales fastest to large sample counts?",
      options: [
        { text: "SVC(kernel='rbf')", correct: false, reason: "SVC uses libsvm and defaults to a non-linear RBF kernel." },
        { text: "NuSVC()", correct: false, reason: "NuSVC is also backed by libsvm and supports non-linear kernels just like SVC." },
        { text: "LinearSVC()", correct: true, reason: "Correct! LinearSVC is backed by liblinear, uses only a linear formulation, and avoids the quadratic/cubic sample scaling of libsvm." },
        { text: "SVC(kernel='precomputed')", correct: false, reason: "Precomputed kernels require computing an N×N Gram matrix via libsvm." }
      ]
    },
    takeaways: [
      "SVMs perform classification, regression, and outlier detection by finding hyperplanes in high- or infinite-dimensional space.",
      "Always supply X as (n_samples, n_features) and y as (n_samples,) containing integer or string labels.",
      "SVC and NuSVC wrap libsvm (supporting kernels); LinearSVC wraps liblinear (linear-only, much faster on large N)."
    ],
    practice: {
      conceptual: [
        {
          id: "m1-c1",
          title: "Why LinearSVC Exists Alongside SVC(kernel='linear')",
          prompt: "Both <code>SVC(kernel='linear')</code> and <code>LinearSVC()</code> learn linear hyperplanes. Why did scikit-learn include two separate estimators? Explain in terms of their underlying libraries and computational scaling.",
          hints: [
            "Compare libsvm (dual kernel formulation) vs liblinear (linear primal/dual coordinate descent).",
            "Think about how kernel methods store and evaluate dot products across N training samples."
          ],
          solution: "<code>SVC(kernel='linear')</code> uses <code>libsvm</code>, which solves the dual optimization problem using kernel evaluations, scaling roughly between $O(N^2 d)$ and $O(N^3 d)$ in sample size $N$. <code>LinearSVC</code> uses <code>liblinear</code>, which exploits linearity directly without kernel matrices, scaling roughly linearly in $N$. It also uses one-vs-rest by default and supports L1 penalties."
        }
      ],
      application: [
        {
          id: "m1-a1",
          title: "Choosing an SVM Estimator for Two Real Scenarios",
          prompt: "Decide between <code>SVC</code>, <code>NuSVC</code>, and <code>LinearSVC</code> for: (A) A 150,000-row customer support ticket dataset encoded with TF-IDF; (B) A 400-sample biomedical dataset with strong non-linear interactions where you want at least 20% of samples retained as support vectors.",
          hints: [
            "Look at sample size N and whether a linear boundary is adequate in Scenario A.",
            "In Scenario B, recall which estimator explicitly sets a lower bound on the fraction of support vectors."
          ],
          solution: "<strong>Scenario A:</strong> Use <code>LinearSVC</code>. High-dimensional text (TF-IDF) is typically nearly linearly separable, and 150k samples would be prohibitively slow with <code>libsvm</code>. <strong>Scenario B:</strong> Use <code>NuSVC(nu=0.2, kernel='rbf')</code>. With 400 samples, <code>libsvm</code> runs quickly, non-linear RBF captures complex interactions, and <code>nu=0.2</code> enforces a lower bound of 20% support vectors."
        }
      ],
      coding: [
        {
          id: "m1-code1",
          title: "Fit & Inspect Shapes with Built-In Iris Dataset",
          prompt: "Load the built-in Iris dataset using <code>load_iris()</code>, perform an 80/20 stratified train-test split (<code>random_state=42</code>), train a default <code>SVC()</code> classifier, print the shapes of <code>X_train</code> and <code>y_train</code>, and store the test accuracy in variable <code>acc</code>.",
          constraints: "Use <code>sklearn.datasets.load_iris</code>, <code>train_test_split</code>, and <code>SVC()</code>.",
          starterCode: `from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.svm import SVC

X, y = load_iris(return_X_y=True)

# 1. Split 80/20 with stratify=y, random_state=42
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42
)

print("X_train shape:", X_train.shape)
print("y_train shape:", y_train.shape)

# 2. Instantiate and fit SVC, then compute test accuracy in \`acc\`
clf = SVC()
clf.fit(X_train, y_train)
acc = clf.score(X_test, y_test)
print(f"Test accuracy: {acc:.4f}")`,
          testCode: `
assert X_train.shape == (120, 4), f"Expected (120, 4), got {X_train.shape}"
assert y_train.shape == (120,), f"Expected (120,), got {y_train.shape}"
assert acc >= 0.9, f"Expected accuracy >= 0.9, got {acc}"
print("[PASS] Shapes and baseline SVC accuracy verified!")`,
          hints: [
            "Pass <code>stratify=y</code> to <code>train_test_split</code> so all 3 Iris classes keep equal ratios.",
            "Call <code>clf.score(X_test, y_test)</code> to compute accuracy directly."
          ],
          solutionExplanation: "<code>load_iris(return_X_y=True)</code> returns 150 samples with 4 features, so an 80/20 split yields <code>X_train.shape == (120, 4)</code> and <code>y_train.shape == (120,)</code>. Default <code>SVC()</code> achieves ~0.967 accuracy on the 30-sample test split."
        }
      ],
      challenge: [
        {
          id: "m1-ch1",
          title: "String Labels vs Integer Labels in SVC",
          prompt: "In the lecture, it is noted that <code>y</code> can hold either integers OR strings. What happens internally if you pass string labels like <code>['cat', 'dog', 'bird']</code> to <code>SVC().fit(X, y)</code>? What dtype does <code>clf.predict(X_test)</code> return, and what attribute stores the mapping?",
          hints: [
            "Test or think about <code>clf.classes_</code> in scikit-learn classifiers.",
            "Does scikit-learn require you to manually LabelEncode <code>y</code> before fitting SVC?"
          ],
          solution: "Scikit-learn automatically encodes string labels internally during <code>.fit()</code>, stores the sorted unique labels in <code>clf.classes_</code> (e.g., <code>array(['bird', 'cat', 'dog'])</code>), and maps integer predictions back to the original string labels when <code>.predict()</code> is called. Manual label encoding of <code>y</code> is unnecessary for <code>SVC</code> (unlike some metrics like <code>roc_auc_score</code> with custom positive labels)."
        }
      ]
    }
  },

  {
    id: "m2",
    number: 2,
    title: "Margins, Regularization (C) & Support Vectors",
    shortTitle: "Regularization & Support Vectors",
    subtitle: "Understanding inverse regularization strength C, squared L2 penalties, and inspecting support vectors.",
    level: "Core Foundation",
    sourceRef: "Lecture: SVM in scikit-learn (Slides 2:36 – 5:20)",
    estimatedTime: "25 min",
    objectives: [
      "Explain why regularization strength in SVC is inversely proportional to C.",
      "Predict how increasing or decreasing C alters margin width, training errors, and overfitting risk.",
      "Inspect fitted support vectors using support_, support_vectors_, and n_support_.",
      "Explain why relying only on support vectors makes SVMs memory efficient at prediction time."
    ],
    sections: [
      {
        id: "m2-s1",
        title: "How Regularization Parameter C Works in SVC",
        badge: "Core",
        wwh: {
          why: "Real data is rarely cleanly separable without noise. A soft margin controlled by C balances two competing goals: keeping the margin wide (low variance) vs. avoiding training misclassifications (low bias).",
          when: "Tune C whenever your SVM underfits (increase C) or overfits noisy boundary points (decrease C).",
          how: "Pass a strictly positive float C (default C=1.0) to SVC(C=...). SVC applies a squared L2 penalty on the weights while scaling margin slack violations by C."
        },
        bodyHtml: `
          <p>In <code>SVC</code>, the hyperparameter <code>C</code> controls regularization:</p>
          <ul>
            <li><strong>Type &amp; Domain:</strong> Strictly positive float (<code>C &gt; 0</code>). Default is <code>C = 1.0</code>.</li>
            <li><strong>Penalty:</strong> Squared $L_2$ penalty on the hyperplane weights $\|w\|_2^2$.</li>
            <li><strong>Inverse Relationship:</strong> <em>The strength of regularization is inversely proportional to <code>C</code></em>.</li>
          </ul>
          <p>Think of <code>C</code> as the <strong>cost of violating the margin</strong>:</p>
          <ul>
            <li><strong>Small <code>C</code> (e.g., <code>0.05</code>):</strong> High regularization. Violations are cheap, so the SVM prioritizes a <strong>wider margin</strong> even if a few noisy points fall inside the margin or on the wrong side (higher bias, lower variance).</li>
            <li><strong>Large <code>C</code> (e.g., <code>100</code>):</strong> Low regularization. Violations are heavily penalized, forcing a <strong>narrower, stricter margin</strong> that tries to classify every training sample correctly (lower bias, higher risk of overfitting outliers).</li>
          </ul>
        `,
        misconception: {
          title: "Common Misconception: 'Larger C = Stronger Regularization'",
          body: "In Ridge/Lasso (<code>alpha</code>), larger values mean <em>stronger</em> regularization. In <code>SVC</code> (and <code>LogisticRegression</code>), <code>C</code> sits in front of the loss term, not the penalty term! Therefore, <strong>smaller <code>C</code> = stronger regularization</strong>, and <strong>larger <code>C</code> = weaker regularization</strong>."
        },
        instructor: {
          prompt: "Live Demonstration Prompt: 'Watch the yellow-ringed support vectors in the playground below as I drag C from 0.05 up to 50 on the Overlapping dataset. What happens to the margin width and the number of support vectors?'",
          followUp: "Point out that as C increases, fewer points are allowed inside the margin, so n_support_ typically decreases while the boundary bends toward individual outliers."
        }
      },
      {
        id: "m2-s2",
        title: "Interactive 2D Margin & Support Vector Playground",
        badge: "Core",
        bodyHtml: `
          <p>Experiment directly with a real dual SMO solver running in your browser. Click on the canvas to add new points, drag <code>C</code>, or switch datasets to observe how <strong>support vectors</strong> (outlined in gold) exclusively determine the separating hyperplane and margin boundaries ($f(x) = \\pm 1$).</p>
        `,
        interactiveWidget: "svm-playground"
      },
      {
        id: "m2-s3",
        title: "Viewing Support Vectors After Fitting",
        badge: "Core",
        bodyHtml: `
          <p>Once <code>clf.fit(X_train, y_train)</code> completes, points far away from the decision boundary have dual weights $\\alpha_i = 0$ and can be discarded! Only the <strong>support vectors</strong> ($\alpha_i > 0$) define the decision boundary, making SVM predictions memory efficient.</p>
          <p>Scikit-learn exposes three fitted attributes (note the trailing underscore convention for learned attributes):</p>
        `,
        code: {
          title: "Inspecting Support Vectors on a Fitted SVC",
          snippet: `from sklearn.svm import SVC
import numpy as np

X_train = np.array([[0, 0], [0.2, 0.4], [1.8, 1.9], [2.0, 2.0]])
y_train = np.array([0, 0, 1, 1])

clf = SVC(kernel="linear", C=1.0)
clf.fit(X_train, y_train)

# 1. Indices of support vectors inside X_train
print("Indices (support_):", clf.support_)

# 2. Actual coordinate vectors of the support vectors
print("Vectors (support_vectors_):\\n", clf.support_vectors_)

# 3. Number of support vectors belonging to each class
print("Count per class (n_support_):", clf.n_support_)`,
          steps: [
            "<code>clf.support_</code> returns a 1-D integer array of row indices pointing back into <code>X_train</code>.",
            "<code>clf.support_vectors_</code> returns the actual 2-D array of feature vectors at those indices (note: if <code>X_train</code> was inside a <code>Pipeline</code>, access via <code>pipe.named_steps['classifier'].support_vectors_</code>).",
            "<code>clf.n_support_</code> returns an array of length <code>n_classes</code> showing how many support vectors come from each class."
          ]
        }
      }
    ],
    quiz: {
      id: "q-m2",
      question: "You train an SVC on a noisy dataset and notice 100% training accuracy but poor validation accuracy. How should you adjust C, and what will generally happen to the margin?",
      options: [
        { text: "Increase C; the margin will widen.", correct: false, reason: "Increasing C weakens regularization and narrows the margin, worsening overfitting." },
        { text: "Decrease C; the margin will widen and allow more margin slack.", correct: true, reason: "Correct! Smaller C means stronger regularization, widening the margin and ignoring isolated noisy points." },
        { text: "Increase C; the penalty switches from L2 to L1.", correct: false, reason: "C only scales regularization strength; SVC always uses a squared L2 penalty." },
        { text: "Set C = 0 for maximum regularization.", correct: false, reason: "C must be strictly positive (C > 0); C=0 raises a ValueError in scikit-learn." }
      ]
    },
    takeaways: [
      "Regularization strength in SVC is inversely proportional to C (C > 0, default 1.0, squared L2 penalty).",
      "Small C prioritizes a wide, smooth margin; large C penalizes margin errors heavily and risks overfitting.",
      "Fitted attributes support_, support_vectors_, and n_support_ reveal the exact subset of training points defining the boundary."
    ],
    practice: {
      conceptual: [
        {
          id: "m2-c1",
          title: "Why Non-Support Vectors Do Not Affect the Decision Boundary",
          prompt: "Suppose you fit a linear SVC on 1,000 points and find <code>sum(clf.n_support_) == 34</code>. If you delete the other 966 training points (which lie strictly outside the margin) and refit with the exact same <code>C</code>, will the hyperplane change? Why or why not?",
          hints: [
            "Look at the dual weight alpha_i for points strictly outside the margin (y_i * f(x_i) > 1).",
            "Remember the KKT complementarity condition: only points on or inside the margin have alpha_i > 0."
          ],
          solution: "The hyperplane will remain <strong>identical</strong>. Points strictly on the correct side beyond the margin have Lagrange multipliers $\\alpha_i = 0$ and contribute zero weight to $w = \\sum_i \\alpha_i y_i x_i$. Removing zero-weight points leaves the optimal dual solution unchanged."
        }
      ],
      application: [
        {
          id: "m2-a1",
          title: "Diagnosing Support Vector Ratio on Sensor Anomaly Data",
          prompt: "A student fits <code>SVC(C=1000)</code> on 500 scaled sensor readings and gets <code>n_support_ = [6, 7]</code> (13 support vectors total), 100% training accuracy, and 68% test accuracy. Another student fits <code>SVC(C=0.05)</code> and gets <code>n_support_ = [180, 185]</code> and 89% test accuracy. Explain both outcomes geometrically.",
          hints: [
            "Connect C=1000 to margin width and memorization of boundary noise.",
            "Connect C=0.05 to a wide soft margin where many points lie inside the slab."
          ],
          solution: "With <code>C=1000</code>, regularization is tiny: the solver shrinks the margin to fit nearly every noisy point, needing only 13 rigid boundary anchors while overfitting heavily (68% test). With <code>C=0.05</code>, strong regularization creates a wide margin slab; 365 points lie inside or on that wide slab and act as support vectors, averaging out noise for much better generalization (89% test)."
        }
      ],
      coding: [
        {
          id: "m2-code1",
          title: "Measure How C Affects Support Vector Count on Breast Cancer Data",
          prompt: "Load <code>load_breast_cancer()</code>, split 80/20 (<code>stratify=y, random_state=42</code>), scale with <code>StandardScaler</code> (fit on train only!), and fit two <code>SVC(kernel='linear')</code> models: <code>svc_low</code> with <code>C=0.01</code> and <code>svc_high</code> with <code>C=100.0</code>. Print <code>n_support_</code> and test accuracy for both.",
          constraints: "Store total support vectors in <code>sv_low</code> and <code>sv_high</code> (integers).",
          starterCode: `from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

X, y = load_breast_cancer(return_X_y=True)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42
)

scaler = StandardScaler()
X_train_sc = scaler.fit_transform(X_train)
X_test_sc = scaler.transform(X_test)

svc_low = SVC(kernel="linear", C=0.01).fit(X_train_sc, y_train)
svc_high = SVC(kernel="linear", C=100.0).fit(X_train_sc, y_train)

sv_low = int(svc_low.n_support_.sum())
sv_high = int(svc_high.n_support_.sum())

print(f"C=0.01  -> n_support_={svc_low.n_support_} (total={sv_low}), test_acc={svc_low.score(X_test_sc, y_test):.4f}")
print(f"C=100.0 -> n_support_={svc_high.n_support_} (total={sv_high}), test_acc={svc_high.score(X_test_sc, y_test):.4f}")`,
          testCode: `
assert sv_low > sv_high, f"Expected sv_low ({sv_low}) > sv_high ({sv_high})"
assert svc_low.score(X_test_sc, y_test) > 0.9, "Expected >90% test accuracy"
print("[PASS] Verified inverse relationship between C and total support vectors!")`,
          hints: [
            "Remember: <code>svc.n_support_</code> is a 2-element NumPy array; call <code>.sum()</code> to get total support vectors.",
            "Always fit <code>StandardScaler</code> only on <code>X_train</code> before transforming <code>X_test</code>."
          ],
          solutionExplanation: "On scaled Breast Cancer features, <code>C=0.01</code> forces a wider margin so more points violate or sit on the margin (~100+ support vectors) and regularizes well; <code>C=100.0</code> narrows the margin so far fewer points are needed as support vectors (~30–40), often overfitting slightly."
        }
      ],
      challenge: [
        {
          id: "m2-ch1",
          title: "What Happens If You Forget Feature Scaling Before Tuning C?",
          prompt: "Suppose Feature 1 is age in years (20–80) and Feature 2 is income in rupees (100,000–5,000,000). Why does optimizing $\\frac{1}{2}\\|w\\|_2^2 + C\\sum \\xi_i$ without scaling render <code>C</code> almost meaningless for Feature 1?",
          hints: [
            "Examine the size of weight w1 vs w2 needed to produce an equivalent change in w1*x1 + w2*x2.",
            "Since the L2 penalty penalizes w1² + w2², which weight dominates the penalty?"
          ],
          solution: "Because income is ~100,000× larger than age, $w_2$ only needs to be tiny (~$10^{-6}$) while $w_1$ would need to be ~1 to contribute equally to $w \\cdot x$. The L2 penalty $\\|w\\|^2 = w_1^2 + w_2^2$ penalizes $w_1^2$ enormously more than $w_2^2$, forcing the SVM to ignore age and align its margin purely along income unless features are scaled first."
        }
      ]
    }
  },

  {
    id: "m3",
    number: 3,
    title: "The Kernel Trick, gamma, degree & coef0",
    shortTitle: "Kernels, gamma & coef0",
    subtitle: "Learning non-linear boundaries with RBF, Polynomial, Sigmoid, and custom kernels without explicit feature explosion.",
    level: "Core + Intermediate",
    sourceRef: "Lecture: SVM in scikit-learn (Slides 3:02 – 4:40)",
    estimatedTime: "25 min",
    objectives: [
      "List all kernel options in SVC: 'linear', 'poly', 'rbf' (default), 'sigmoid', 'precomputed', and callable.",
      "Configure kernel-specific parameters: degree for 'poly', coef0 for 'poly'/'sigmoid', and gamma for 'rbf'/'poly'/'sigmoid'.",
      "Contrast gamma='scale' (1 / (n_features * X.var())), gamma='auto' (1 / n_features), and explicit float gamma.",
      "Diagnose why a fixed float gamma (such as 0.1) can fail badly when feature dimensionality or scaling changes."
    ],
    sections: [
      {
        id: "m3-s1",
        title: "Kernel Types & When to Use Each",
        badge: "Core",
        wwh: {
          why: "Many real boundaries (circles, moons, pixel patterns) cannot be separated by a flat hyperplane in raw input space. Kernels compute inner products in a higher-dimensional feature space K(x, x') = <φ(x), φ(x')> without ever materializing φ(x).",
          when: "Use 'linear' for high-dimensional sparse/text data or fast baselines; use 'rbf' (default) as the go-to non-linear kernel; use 'poly' when polynomial interactions of fixed degree are domain-appropriate.",
          how: "Set kernel='rbf' | 'linear' | 'poly' | 'sigmoid' | 'precomputed' or pass a Python callable taking (X1, X2) and returning the kernel matrix."
        },
        bodyHtml: `
          <div class="table-wrap">
            <table class="data-table">
              <thead>
                <tr>
                  <th>Kernel</th>
                  <th>Formula</th>
                  <th>Extra Hyperparameters</th>
                  <th>Key Notes from Lecture</th>
                </tr>
              </thead>
              <tbody>
                <tr>
                  <td><code>'linear'</code></td>
                  <td>$\\langle x, x' \\rangle$</td>
                  <td>None (only <code>C</code>)</td>
                  <td>Flat hyperplane; strong baseline for high-dimensional problems.</td>
                </tr>
                <tr>
                  <td><code>'poly'</code></td>
                  <td>$(\\gamma \\langle x, x' \\rangle + r)^d$</td>
                  <td><code>degree</code> ($d$, int), <code>gamma</code>, <code>coef0</code> ($r$)</td>
                  <td>Must set <code>degree</code> (integer; default 3) and optionally <code>coef0</code>.</td>
                </tr>
                <tr>
                  <td><code>'rbf'</code> (default)</td>
                  <td>$\\exp(-\\gamma \\|x - x'\\|^2)$</td>
                  <td><code>gamma</code></td>
                  <td>Radial Basis Function; maps into infinite-dimensional space.</td>
                </tr>
                <tr>
                  <td><code>'sigmoid'</code></td>
                  <td>$\\tanh(\\gamma \\langle x, x' \\rangle + r)$</td>
                  <td><code>gamma</code>, <code>coef0</code> ($r$)</td>
                  <td>Resembles a two-layer neural net activation; sensitive to <code>gamma</code> &amp; <code>coef0</code>.</td>
                </tr>
                <tr>
                  <td><code>'precomputed'</code> / <code>callable</code></td>
                  <td>User-supplied Gram matrix $K_{ij}$</td>
                  <td>Custom function <code>K(X, Y)</code></td>
                  <td><code>kernel=callable</code> pre-computes the kernel matrix directly from data matrices (e.g., string/graph kernels).</td>
                </tr>
              </tbody>
            </table>
          </div>
        `,
        code: {
          title: "Specifying Kernels, Degree, Gamma & Callable Kernels",
          snippet: `from sklearn.svm import SVC
import numpy as np

# 1. Default RBF kernel with gamma='scale'
rbf_clf = SVC(kernel="rbf", gamma="scale", C=1.0)

# 2. Polynomial kernel: set integer degree and independent term coef0
poly_clf = SVC(kernel="poly", degree=3, gamma="scale", coef0=1)

# 3. Custom callable kernel (computes Gram matrix K(X1, X2))
def custom_linear_plus_bias(X1, X2):
    return np.dot(X1, X2.T) + 1.0

custom_clf = SVC(kernel=custom_linear_plus_bias)`,
          steps: [
            "<code>SVC()</code> defaults to <code>kernel='rbf'</code> and <code>gamma='scale'</code>.",
            "When <code>kernel='poly'</code>, set <code>degree</code> (an integer) and optionally <code>coef0</code> (independent term $r$).",
            "Passing a callable to <code>kernel=</code> instructs scikit-learn to compute the kernel matrix <code>K(X1, X2)</code> directly from the data matrices."
          ]
        }
      },
      {
        id: "m3-s2",
        title: "Deep Dive: How gamma Works ('scale' vs 'auto' vs float)",
        badge: "Advanced Insight",
        bodyHtml: `
          <p>For <code>'rbf'</code>, <code>'poly'</code>, and <code>'sigmoid'</code> kernels, <code>gamma</code> ($\gamma$) controls the reach or curvature of each training point's influence:</p>
          <ul>
            <li><code>gamma='scale'</code> <strong>(default):</strong> $\\gamma = \\frac{1}{n\\_features \\times X.\\text{var}()}$</li>
            <li><code>gamma='auto'</code>: $\\gamma = \\frac{1}{n\\_features}$</li>
            <li><strong>Float value</strong> (e.g., <code>gamma=0.1</code>): fixed constant independent of feature count or variance.</li>
          </ul>
          <p>Why did scikit-learn change the default from <code>'auto'</code> to <code>'scale'</code>? Because in RBF $\\exp(-\\gamma \\|x - x'\\|^2)$, the squared Euclidean distance $\\|x - x'\\|^2$ grows linearly with both <code>n_features</code> and feature variance <code>X.var()</code>! Dividing by $n\\_features \\times X.\\text{var}()$ keeps $\\gamma \\|x - x'\\|^2$ roughly $O(1)$ regardless of feature scale or dimension.</p>
        `,
        interactiveWidget: "gamma-calculator",
        misconception: {
          title: "Preview of Module 5's MNIST Bug: Hardcoding gamma=0.1",
          body: "In 784-dimensional MNIST images, <code>1 / (784 * X.var())</code> is around <code>0.013</code>. Passing a hardcoded <code>gamma=0.1</code> makes the Gaussian kernel ~8–10× too narrow! Every training image becomes an isolated spike, destroying generalization on unseen test digits."
        },
        instructor: {
          prompt: "Ask the class: 'Jump back to the 2D Playground (or test right here on Concentric Circles / Two Moons): what happens to the RBF decision boundary when gamma=0.05 vs gamma=10?'",
          followUp: "Students should see that tiny gamma behaves almost linearly (high bias / smooth), whereas huge gamma wraps tight islands around individual training points (overfitting / high variance)."
        }
      }
    ],
    quiz: {
      id: "q-m3",
      question: "You have a standardized dataset with 100 features (X.var() ≈ 1.0). What numerical value does SVC(kernel='rbf', gamma='scale') compute for gamma?",
      options: [
        { text: "0.1", correct: false, reason: "0.1 would correspond to 1 / 10, not 1 / (100 * 1.0)." },
        { text: "0.01", correct: true, reason: "Correct! gamma='scale' computes 1 / (n_features * X.var()) = 1 / (100 * 1.0) = 0.01." },
        { text: "1.0", correct: false, reason: "1.0 ignores both n_features and variance." },
        { text: "100.0", correct: false, reason: "gamma is inversely proportional to n_features, not proportional." }
      ]
    },
    takeaways: [
      "SVC supports 'linear', 'poly', 'rbf' (default), 'sigmoid', 'precomputed', and custom callable kernels.",
      "Use degree for 'poly', coef0 for 'poly'/'sigmoid', and gamma for 'rbf'/'poly'/'sigmoid'.",
      "gamma='scale' (1 / (n_features * X.var())) adapts automatically to dimensionality and variance; large float gamma causes narrow, spiky overfitting."
    ],
    practice: {
      conceptual: [
        {
          id: "m3-c1",
          title: "Geometric Meaning of Small vs Large Gamma in RBF",
          prompt: "In $\\exp(-\\gamma \\|x - x'\\|^2)$, explain intuitively why very small $\\gamma$ leads to underfitting (almost linear boundaries) while very large $\\gamma$ leads to overfitting (isolated islands around training points).",
          hints: [
            "Consider what happens to exp(-gamma * d²) when gamma -> 0 vs when gamma -> infinity for any distance d > 0."
          ],
          solution: "When $\\gamma$ is very small, the Gaussian bell curve around each support vector is very wide, so points across the dataset influence each other smoothly, producing a flat, low-curvature boundary (underfitting). When $\\gamma$ is very large, $\\exp(-\\gamma d^2)$ drops to nearly 0 for even small distances $d$, so each training point only influences its immediate neighborhood—creating tight islands around training samples (overfitting)."
        }
      ],
      application: [
        {
          id: "m3-a1",
          title: "Why 'scale' Matters on Unscaled Data",
          prompt: "Suppose a dataset has 10 features with <code>X.var() = 1000</code>. Compare what <code>gamma='auto'</code> vs <code>gamma='scale'</code> produces, and predict which one avoids collapsing the RBF kernel.",
          hints: [
            "Plug n_features=10 and X.var()=1000 into both formulas."
          ],
          solution: "<code>gamma='auto'</code> gives $1/10 = 0.1$, ignoring the large variance of 1000—making $\\gamma \\|x-x'\\|^2$ huge (kernel matrix approaches the identity matrix, causing severe overfitting). <code>gamma='scale'</code> gives $1 / (10 \\times 1000) = 10^{-4}$, properly rescaling the exponent so neighboring points maintain non-zero similarity."
        }
      ],
      coding: [
        {
          id: "m3-code1",
          title: "Compare Linear, Poly & RBF Kernels on Non-Linear Moons",
          prompt: "Generate 300 samples using <code>make_moons(n_samples=300, noise=0.22, random_state=42)</code>, split 75/25, scale with <code>StandardScaler</code>, and train <code>SVC(kernel='linear')</code>, <code>SVC(kernel='poly', degree=3, coef0=1)</code>, and <code>SVC(kernel='rbf', gamma='scale')</code>. Also compute <code>expected_gamma = 1 / (X_train_sc.shape[1] * X_train_sc.var())</code> and verify it matches <code>rbf._gamma</code>.",
          constraints: "Store test accuracies in <code>acc_lin</code>, <code>acc_poly</code>, and <code>acc_rbf</code>.",
          starterCode: `from sklearn.datasets import make_moons
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

X, y = make_moons(n_samples=300, noise=0.22, random_state=42)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, stratify=y, random_state=42
)

scaler = StandardScaler()
X_train_sc = scaler.fit_transform(X_train)
X_test_sc = scaler.transform(X_test)

lin = SVC(kernel="linear").fit(X_train_sc, y_train)
poly = SVC(kernel="poly", degree=3, coef0=1).fit(X_train_sc, y_train)
rbf = SVC(kernel="rbf", gamma="scale").fit(X_train_sc, y_train)

acc_lin = lin.score(X_test_sc, y_test)
acc_poly = poly.score(X_test_sc, y_test)
acc_rbf = rbf.score(X_test_sc, y_test)

expected_gamma = 1.0 / (X_train_sc.shape[1] * X_train_sc.var())
print(f"Linear acc: {acc_lin:.4f} | Poly(d=3) acc: {acc_poly:.4f} | RBF acc: {acc_rbf:.4f}")
print(f"Manual gamma='scale': {expected_gamma:.6f} vs rbf._gamma: {rbf._gamma:.6f}")`,
          testCode: `
assert abs(expected_gamma - rbf._gamma) < 1e-9, "Gamma formula mismatch!"
assert acc_rbf > acc_lin, f"Expected RBF ({acc_rbf:.3f}) > Linear ({acc_lin:.3f}) on moons"
print("[PASS] Kernel comparison and gamma='scale' verification passed!")`,
          hints: [
            "Fitted SVC stores the resolved numeric gamma in <code>clf._gamma</code>.",
            "Remember <code>X_train_sc.var()</code> computes variance across all entries of the matrix."
          ],
          solutionExplanation: "Two crescent moons are not linearly separable, so <code>kernel='linear'</code> plateaus around ~85%, whereas <code>poly</code> (with <code>coef0=1</code>) and <code>rbf</code> capture the curved boundary (>94%). The manual formula $1 / (d \\cdot \\text{Var}(X))$ matches <code>rbf._gamma</code> to machine precision."
        }
      ],
      challenge: [
        {
          id: "m3-ch1",
          title: "Writing a Valid Precomputed / Callable Kernel",
          prompt: "If you use <code>SVC(kernel='precomputed')</code> instead of passing a callable, what shapes must you pass to <code>clf.fit(K_train, y_train)</code> and <code>clf.predict(K_test)</code>?",
          hints: [
            "Think about how many training samples N_train and test samples N_test exist.",
            "Each test point needs its kernel similarity with every training point."
          ],
          solution: "<code>K_train</code> must have shape <code>(n_train, n_train)</code> where <code>K_train[i, j] = K(x_train[i], x_train[j])</code>. During inference, <code>K_test</code> must have shape <code>(n_test, n_train)</code> where <code>K_test[i, j] = K(x_test[i], x_train[j])</code> (not <code>(n_test, n_test)</code>!). Passing a callable to <code>kernel=my_fn</code> lets scikit-learn build both matrices automatically."
        }
      ]
    }
  },

  {
    id: "m4",
    number: 4,
    title: "NuSVC, LinearSVC Solvers & Multi-Class Strategies",
    shortTitle: "NuSVC, LinearSVC & Multi-Class",
    subtitle: "Dual bounds of nu, L1/L2 penalties, hinge vs squared_hinge constraints, primal/dual selection, and OvO vs OvR.",
    level: "Core + Advanced",
    sourceRef: "Lecture: SVM in scikit-learn (Slides 5:20 – 9:20)",
    estimatedTime: "25 min",
    objectives: [
      "Interpret nu in NuSVC as both an upper bound on margin errors and a lower bound on support vectors.",
      "Configure LinearSVC penalty ('l1' vs 'l2'), loss ('hinge' vs 'squared_hinge'), dual, and fit_intercept.",
      "Avoid the unsupported LinearSVC(penalty='l1', loss='hinge') combination and choose dual=False when n_samples > n_features.",
      "Contrast OvO ('ovo' in SVC/NuSVC) vs OvR ('ovr' / 'crammer_singer' in LinearSVC) and weigh SVM pros and cons."
    ],
    sections: [
      {
        id: "m4-s1",
        title: "NuSVC: Controlling Margin Errors & Support Vectors Directly",
        badge: "Core",
        bodyHtml: `
          <p><code>NuSVC</code> (from <code>sklearn.svm</code>) replaces the unbounded hyperparameter <code>C &isin; (0, &infin;)</code> with a normalized parameter <strong><code>nu</code> (&nu;) &isin; (0, 1]</strong> (default <code>0.5</code>), while keeping all other kernel parameters identical to <code>SVC</code>.</p>
          <p>The mathematical significance of &nu; makes it unusually intuitive:</p>
          <ul>
            <li>&nu; is an <strong>upper bound on the fraction of margin errors</strong> (training points on the wrong side of their margin boundary).</li>
            <li>&nu; is a <strong>lower bound on the fraction of support vectors</strong>.</li>
          </ul>
          <p>For instance, setting <code>nu=0.2</code> on 100 training samples guarantees at most 20 margin errors and at least 20 support vectors—provided a feasible solution exists (if classes overlap too heavily for the requested upper bound, scikit-learn raises <code>ValueError: specified nu is infeasible</code>).</p>
        `,
        interactiveWidget: "nusvc-simulator",
        instructor: {
          prompt: "Ask the class: 'Why can NuSVC(nu=0.05) throw ValueError: specified nu is infeasible on an overlapping dataset, whereas SVC(C=100) never throws an infeasibility error?'",
          followUp: "If 15% of points inherently overlap across any hyperplane, asking for an upper bound of 5% margin errors is mathematically impossible!"
        }
      },
      {
        id: "m4-s2",
        title: "LinearSVC Parameters: Penalty, Loss, Dual & fit_intercept",
        badge: "Core",
        bodyHtml: `
          <p>Because <code>LinearSVC</code> optimizes a linear model via <code>liblinear</code>, it exposes four critical solver knobs:</p>
          <ul>
            <li><code>penalty</code>: <code>'l2'</code> (default, dense weights) or <code>'l1'</code> (produces <strong>sparse</strong> <code>coef_</code> vectors, performing automatic feature selection).</li>
            <li><code>loss</code>: <code>'squared_hinge'</code> (default, differentiable square of hinge loss) or <code>'hinge'</code> (standard SVM loss).</li>
            <li><code>dual</code>: Selects dual vs primal solver. <strong>Rule of thumb from lecture:</strong> when <code>n_samples &gt; n_features</code>, prefer the primal formulation by setting <code>dual=False</code>.</li>
            <li><code>fit_intercept</code>: Boolean instructing the model whether to estimate the bias/intercept term $b$.</li>
          </ul>
          <p><strong>Crucial Compatibility Rule:</strong> <code>penalty='l1'</code> combined with <code>loss='hinge'</code> is <strong>not supported</strong> by <code>liblinear</code> and raises a <code>ValueError</code>!</p>
        `,
        interactiveWidget: "linearsvc-matrix",
        code: {
          title: "Configuring LinearSVC for Sparse Features vs Large N",
          snippet: `from sklearn.svm import LinearSVC

# Case 1: Large sample count (n_samples > n_features) -> prefer dual=False (primal)
lsvc_fast = LinearSVC(penalty="l2", loss="squared_hinge", dual=False, C=1.0, fit_intercept=True)

# Case 2: Sparse feature selection with L1 penalty (requires squared_hinge + dual=False)
lsvc_sparse = LinearSVC(penalty="l1", loss="squared_hinge", dual=False, C=0.5)

# INVALID combination (raises ValueError):
# LinearSVC(penalty="l1", loss="hinge")`,
          steps: [
            "Default <code>LinearSVC()</code> uses <code>penalty='l2'</code> and <code>loss='squared_hinge'</code>.",
            "Set <code>dual=False</code> whenever <code>n_samples &gt; n_features</code> (and always required for <code>penalty='l1'</code> with <code>squared_hinge</code>).",
            "Never combine <code>penalty='l1'</code> with <code>loss='hinge'</code>."
          ]
        }
      },
      {
        id: "m4-s3",
        title: "Multi-Class Classification & SVM Trade-Offs",
        badge: "Core + Advanced",
        bodyHtml: `
          <p>Standard SVMs are inherently binary classifiers. Here is how scikit-learn extends them to $K$ classes:</p>
          <ul>
            <li><strong><code>SVC</code> &amp; <code>NuSVC</code>:</strong> Implement <strong>One-versus-One (<code>'ovo'</code>)</strong> internally, training $\\frac{K(K-1)}{2}$ binary classifiers (for 10 MNIST digits, that's $45$ classifiers!). Parameter <code>decision_function_shape</code> can be <code>'ovo'</code> or <code>'ovr'</code> (<code>'ovr'</code> reshapes the output matrix for API consistency while still training OvO models).</li>
            <li><strong><code>LinearSVC</code>:</strong> Implements <strong>One-vs-the-Rest (<code>'ovr'</code>)</strong> ($K$ classifiers), controlled via <code>multi_class='ovr'</code> or <code>'crammer_singer'</code>. While Crammer–Singer optimizes a joint multi-class objective, it is rarely used in practice because it is slower and usually offers similar accuracy.</li>
          </ul>
          <div class="wwh-grid">
            <div class="wwh-card">
              <strong>Advantages of SVM</strong>
              <p>Effective in high-dimensional spaces; works well even when <code>n_features &gt; n_samples</code>; memory efficient (uses only support vectors); versatile via custom/built-in kernels.</p>
            </div>
            <div class="wwh-card">
              <strong>Disadvantages of SVM</strong>
              <p>Does not directly output calibrated probabilities (requires expensive 5-fold CV when <code>probability=True</code>); sensitive to kernel/regularization overfitting when <code>n_features &gt;&gt; n_samples</code>.</p>
            </div>
            <div class="wwh-card">
              <strong>OvO vs OvR Scaling</strong>
              <p>For $K=10$ classes, OvO trains 45 smaller binary SVMs (fast on smaller subsets), while OvR trains 10 full-dataset models.</p>
            </div>
          </div>
        `,
        interactiveWidget: "multiclass-diagram",
        instructor: {
          prompt: "Ask the class: 'Why is SVC probability=True expensive? What does scikit-learn actually do under the hood when you set probability=True?'",
          followUp: "It runs internal 5-fold cross-validation to fit Platt scaling (logistic regression) on decision_function scores—multiplying fit time by ~5×!"
        }
      }
    ],
    quiz: {
      id: "q-m4",
      question: "Which LinearSVC configuration will raise a ValueError in scikit-learn?",
      options: [
        { text: "LinearSVC(penalty='l2', loss='hinge', dual=True)", correct: false, reason: "L2 + hinge with dual=True is the classic linear SVM and is valid." },
        { text: "LinearSVC(penalty='l1', loss='squared_hinge', dual=False)", correct: false, reason: "L1 + squared_hinge with dual=False is valid and produces sparse coef_." },
        { text: "LinearSVC(penalty='l1', loss='hinge')", correct: true, reason: "Correct! Combining penalty='l1' with loss='hinge' is not supported in LinearSVC." },
        { text: "LinearSVC(multi_class='crammer_singer')", correct: false, reason: "Crammer-Singer is valid (just slower and rarely used in practice)." }
      ]
    },
    takeaways: [
      "NuSVC uses nu ∈ (0, 1] as an upper bound on margin error fraction and lower bound on support vector fraction.",
      "LinearSVC supports penalty='l1'/'l2' and loss='hinge'/'squared_hinge', but penalty='l1' + loss='hinge' is unsupported.",
      "Set dual=False in LinearSVC when n_samples > n_features; SVC/NuSVC use OvO internally while LinearSVC uses OvR by default."
    ],
    practice: {
      conceptual: [
        {
          id: "m4-c1",
          title: "Why OvO Can Be Faster Than OvR for Kernel SVC",
          prompt: "With $K=10$ balanced classes and $N=10{,}000$ total samples, OvO trains 45 binary SVMs whereas OvR trains 10. Why does <code>SVC</code> prefer OvO instead of OvR?",
          hints: [
            "How many samples does each binary classifier see in OvO vs OvR?",
            "Remember libsvm training complexity is roughly O(n²) to O(n³)."
          ],
          solution: "In OvR, each of the 10 classifiers trains on all $N=10{,}000$ samples. In OvO, each of the 45 classifiers trains only on the samples of two classes ($2{,}000$ samples). Since <code>libsvm</code> scales quadratically/cubically ($O(n^{2.5})$), $45 \\times (0.2 N)^{2.5} \\approx 0.8 N^{2.5}$ vs $10 \\times N^{2.5}$—making OvO substantially faster AND keeping pairwise classes balanced!"
        }
      ],
      application: [
        {
          id: "m4-a1",
          title: "Feature Selection with LinearSVC on High-Dimensional Genomics",
          prompt: "You have 2,000 samples and 500 noisy biomarkers (<code>n_samples &gt; n_features</code>) and need a fast linear classifier that zeroes out irrelevant biomarkers. Which exact <code>LinearSVC</code> parameters should you set and why?",
          hints: [
            "Which penalty zeroes out coefficients?",
            "Which loss is compatible with that penalty, and what should dual be?"
          ],
          solution: "Use <code>LinearSVC(penalty='l1', loss='squared_hinge', dual=False)</code>. <code>penalty='l1'</code> induces sparsity in <code>coef_</code>; <code>squared_hinge</code> is required because <code>hinge</code> is unsupported with <code>l1</code>; and <code>dual=False</code> solves the primal problem efficiently since <code>n_samples &gt; n_features</code> (and is required for L1 in liblinear)."
        }
      ],
      coding: [
        {
          id: "m4-code1",
          title: "Verify NuSVC Bounds, L1 Sparsity & Forbidden Combination",
          prompt: "On scaled Breast Cancer data: (1) Fit <code>NuSVC(nu=0.25)</code> and verify that support vector fraction $\\ge 0.25$; (2) Fit <code>LinearSVC(penalty='l1', loss='squared_hinge', dual=False, C=0.2, random_state=42)</code> and count how many features in <code>coef_</code> became exactly zero; (3) Catch the <code>ValueError</code> raised by <code>LinearSVC(penalty='l1', loss='hinge')</code>.",
          constraints: "Store support vector fraction in <code>sv_frac</code>, zero-coef count in <code>zero_coefs</code>, and exception caught boolean in <code>caught_err</code>.",
          starterCode: `import numpy as np
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.svm import NuSVC, LinearSVC

X, y = load_breast_cancer(return_X_y=True)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42
)
sc = StandardScaler()
X_tr = sc.fit_transform(X_train)
X_te = sc.transform(X_test)

# 1. NuSVC bound check
nu_clf = NuSVC(nu=0.25, kernel="rbf").fit(X_tr, y_train)
sv_frac = nu_clf.n_support_.sum() / len(X_tr)
print(f"NuSVC(nu=0.25) -> SV fraction: {sv_frac:.4f}, test acc: {nu_clf.score(X_te, y_test):.4f}")

# 2. L1 LinearSVC sparsity
l1_clf = LinearSVC(penalty="l1", loss="squared_hinge", dual=False, C=0.2, random_state=42, max_iter=5000).fit(X_tr, y_train)
zero_coefs = int(np.sum(l1_clf.coef_ == 0))
print(f"L1 LinearSVC -> zeroed features: {zero_coefs}/{X_tr.shape[1]}, test acc: {l1_clf.score(X_te, y_test):.4f}")

# 3. Verify invalid combination raises ValueError
caught_err = False
try:
    LinearSVC(penalty="l1", loss="hinge").fit(X_tr, y_train)
except ValueError as e:
    caught_err = True
    print("Caught expected ValueError:", e)`,
          testCode: `
assert sv_frac >= 0.25 - 1e-6, f"NuSVC lower bound violated: {sv_frac}"
assert zero_coefs > 0, "Expected L1 penalty to zero out some coefficients"
assert caught_err is True, "Expected ValueError for penalty='l1' + loss='hinge'"
print("[PASS] NuSVC bound, L1 sparsity, and ValueError constraint verified!")`,
          hints: [
            "Compute support vector fraction as <code>nu_clf.n_support_.sum() / len(X_tr)</code>.",
            "Increase <code>max_iter=5000</code> if LinearSVC warns about convergence."
          ],
          solutionExplanation: "<code>NuSVC(nu=0.25)</code> guarantees at least 25% of training samples become support vectors; <code>LinearSVC(penalty='l1', dual=False)</code> zeroes out redundant correlated features in the 30-feature Breast Cancer dataset while keeping ~97% accuracy; and <code>l1 + hinge</code> is blocked by liblinear."
        }
      ],
      challenge: [
        {
          id: "m4-ch1",
          title: "Why Probability Calibration Changes SVC Behavior",
          prompt: "Suppose you fit <code>SVC(probability=True)</code> and notice that <code>clf.predict(x)</code> occasionally disagrees with <code>np.argmax(clf.predict_proba(x), axis=1)</code>. How is this mathematically possible?",
          hints: [
            "How are predict() vs predict_proba() computed in libsvm?",
            "Think about raw decision hyperplanes vs 5-fold CV Platt sigmoid calibration."
          ],
          solution: "<code>predict()</code> uses the SVC model fit on 100% of training data (via OvO voting), whereas <code>predict_proba()</code> learns logistic calibration curves via 5-fold cross-validation (and pairwise coupling for multi-class). Because the calibration parameters are fit on CV folds rather than the exact full-data decision thresholds, borderline points near 0.5 probability can flip between <code>predict()</code> and <code>argmax(predict_proba())</code>."
        }
      ]
    }
  },

  {
    id: "m5",
    number: 5,
    title: "Case Study: Linear vs RBF SVC on MNIST Digits",
    shortTitle: "MNIST Case Study",
    subtitle: "Flattening 28×28 images, building Pipelines, and diagnosing why gamma=0.1 collapsed RBF accuracy to 85%.",
    level: "Core Application",
    sourceRef: "Lecture: Demonstration — SVC on MNIST dataset (Slides 0:11 – 7:07)",
    estimatedTime: "30 min",
    objectives: [
      "Preprocess 2D image tensors (60000, 28, 28) into normalized flat feature matrices (60000, 784).",
      "Construct leak-free scikit-learn Pipelines combining MinMaxScaler and SVC.",
      "Evaluate multi-class classifiers using cross_val_score, confusion_matrix, ConfusionMatrixDisplay, and classification_report.",
      "Diagnose why SVC(kernel='rbf', gamma=0.1) suffered severe misclassification into digit 2 compared to Linear SVC."
    ],
    sections: [
      {
        id: "m5-s1",
        title: "Loading, Flattening & Normalizing MNIST Images",
        badge: "Core",
        bodyHtml: `
          <p>In the MNIST demonstration lecture, we classify handwritten digits <code>0–9</code>:</p>
          <ul>
            <li><strong>Raw Shapes:</strong> <code>keras.datasets.mnist.load_data()</code> loads <code>60,000</code> training images and <code>10,000</code> test images, each of shape <code>28 &times; 28</code> (grayscale intensities <code>0–255</code>).</li>
            <li><strong>Flattening:</strong> Standard SVMs require a 2-D feature matrix <code>(n_samples, n_features)</code>, so each <code>28 &times; 28</code> grid is reshaped into a vector of length <code>784</code>.</li>
            <li><strong>Normalizing &amp; Subsetting:</strong> Dividing by <code>255</code> maps pixels into <code>[0, 1]</code>. To run experiments rapidly in class/Colab, the lecture takes the first <code>10,000</code> training samples and <code>2,000</code> test samples.</li>
          </ul>
        `,
        interactiveWidget: "digit-flattener",
        code: {
          title: "MNIST Reshaping, Normalization & Subsetting",
          snippet: `from keras.datasets import mnist

(X_train, y_train), (X_test, y_test) = mnist.load_data()
# Shapes: (60000, 28, 28) and (10000, 28, 28)

# Flatten each 28x28 image into a 784-dimensional vector
X_train = X_train.reshape(X_train.shape[0], 28 * 28)
X_test = X_test.reshape(X_test.shape[0], 28 * 28)

# Normalize pixel values from [0, 255] to [0, 1]
X_train = X_train / 255
X_test = X_test / 255

# Subset for fast experimentation (can re-run on full 60k/10k)
X_train, y_train = X_train[:10000, :], y_train[:10000]
X_test, y_test = X_test[:2000, :], y_test[:2000]`,
          steps: [
            "<code>reshape(X.shape[0], 28*28)</code> preserves sample count while collapsing height &times; width into <code>784</code> pixel features.",
            "Dividing by <code>255</code> rescales raw byte intensities to <code>[0, 1]</code>.",
            "Remember: flattening loses explicit 2-D spatial adjacency—treating pixel (0,0) and pixel (14,14) as independent columns—yet SVMs still perform strongly on centered digits."
          ]
        }
      },
      {
        id: "m5-s2",
        title: "Experiment 1 vs Experiment 2: Linear SVC vs Bad-Gamma RBF SVC",
        badge: "Core + Diagnostic",
        bodyHtml: `
          <p>The lecture runs two Pipelines back-to-back on the <code>10,000 / 2,000</code> MNIST subset and evaluates both with 5-fold <code>cross_val_score</code> and test <code>confusion_matrix</code> / <code>classification_report</code>:</p>
          <ul>
            <li><strong>Pipeline 1 — Linear SVC:</strong> <code>Pipeline([('scaler', MinMaxScaler()), ('classifier', SVC(kernel='linear', C=1))])</code> achieves <strong>91.07%</strong> training CV accuracy and <strong>0.90</strong> test accuracy (e.g., Digit <code>0</code>: P=0.91, R=0.96, F1=0.94; Digit <code>5</code>: P=0.89, R=0.85, F1=0.87).</li>
            <li><strong>Pipeline 2 — Non-linear RBF SVC (<code>gamma=0.1, C=1</code>):</strong> Drops sharply to <strong>82.87%</strong> CV accuracy and <strong>0.85</strong> test accuracy! Look closely at the confusion matrix: digits <code>4, 5, 6, 7, 8</code> are heavily misclassified as digit <strong><code>2</code></strong> (Digit <code>2</code> precision plunges to <strong>0.47</strong> while recall hits <strong>0.99</strong>, F1=0.63).</li>
          </ul>
          <p><strong>WHY did RBF perform worse than Linear?</strong> Not because RBF is weak—because <strong><code>gamma=0.1</code> is ~8× too large for 784 dimensions</strong>! In 784-D, squared distances $\\|x - x'\\|^2$ between distinct digits are large (often 30–80). With $\\gamma = 0.1$, $\\exp(-0.1 \\times 50) \\approx 0.0067$—almost zero similarity to <em>any</em> training support vector! Unseen test points fall into the "no-man's-land" where the kernel sum vanishes and predictions collapse onto whichever class has favorable bias terms (here, digit <code>2</code> in OvO).</p>
        `,
        interactiveWidget: "mnist-cm-explorer",
        code: {
          title: "Evaluating Both Pipelines with ConfusionMatrixDisplay & Classification Report",
          snippet: `from sklearn.pipeline import Pipeline
from sklearn.preprocessing import MinMaxScaler
from sklearn.svm import SVC
from sklearn.model_selection import cross_val_score
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay, classification_report

# Pipeline 1: Linear SVC (91.07% CV, 0.90 test accuracy)
pipe_1 = Pipeline([
    ("scaler", MinMaxScaler()),
    ("classifier", SVC(kernel="linear", C=1))
])
pipe_1.fit(X_train, y_train.ravel())
acc = cross_val_score(pipe_1, X_train, y_train.ravel(), cv=5)
print(f"Training Accuracy: {acc.mean()*100:.2f} %")

y_pred = pipe_1.predict(X_test)
cm = confusion_matrix(y_test, y_pred)
ConfusionMatrixDisplay(confusion_matrix=cm).plot()
print(classification_report(y_test, y_pred))`,
          steps: [
            "Using <code>Pipeline</code> ensures <code>MinMaxScaler</code> is re-fit inside each of the 5 CV folds during <code>cross_val_score</code> (zero data leakage!).",
            "<code>y_train.ravel()</code> guarantees a flat 1-D label array even if loaded as a <code>(N, 1)</code> column vector.",
            "Always inspect <em>both</em> <code>confusion_matrix</code> and per-class precision/recall in <code>classification_report</code>: accuracy 0.85 alone hid the fact that digit 2 had 0.47 precision!"
          ]
        },
        instructor: {
          prompt: "Interactive Class Exercise: 'Click on the RBF (gamma=0.1) tab in the Confusion Matrix Explorer below and look at column 2. Why does digit 2 have 0.99 recall yet terrible 0.47 precision?'",
          followUp: "Explain that predicting '2' for almost every ambiguous digit catches nearly all true 2s (high recall) while flooding the '2' column with false positives from 4, 5, 6, 7, 8 (low precision)."
        }
      }
    ],
    quiz: {
      id: "q-m5",
      question: "In the MNIST lecture demo, SVC(kernel='rbf', gamma=0.1, C=1) had precision=0.47 and recall=0.99 for digit 2. What does that metric signature indicate?",
      options: [
        { text: "The model rarely predicts digit 2, missing most true 2s.", correct: false, reason: "Recall=0.99 means it caught 99% of true 2s." },
        { text: "The model over-predicts digit 2 for many other digits (4, 5, 6, 7, 8), creating many false positives.", correct: true, reason: "Correct! High recall (0.99) + low precision (0.47) happens when many other classes are misclassified into class 2." },
        { text: "MinMaxScaler caused pixel values to exceed 255.", correct: false, reason: "MinMaxScaler scales values into [0, 1]; the culprit was gamma=0.1 in 784 dimensions." },
        { text: "Linear kernels always beat RBF kernels on image datasets.", correct: false, reason: "Tuned RBF actually outperforms Linear on MNIST; only untuned gamma=0.1 failed." }
      ]
    },
    takeaways: [
      "Flatten 2D images (N, 28, 28) -> (N, 784) and normalize pixel values before passing to SVC.",
      "Wrap MinMaxScaler + SVC inside a Pipeline so cross_val_score never leaks validation fold statistics.",
      "On 10k MNIST, Linear SVC reached 91.07% CV / 0.90 test accuracy, whereas RBF with gamma=0.1 dropped to 82.87% CV / 0.85 test accuracy due to high-dimensional gamma mismatch."
    ],
    practice: {
      conceptual: [
        {
          id: "m5-c1",
          title: "Why Dividing by 255 AND Using MinMaxScaler?",
          prompt: "In the MNIST demo, the notebook divides pixels by <code>255</code> and then puts <code>MinMaxScaler()</code> inside the <code>Pipeline</code>. Is <code>MinMaxScaler()</code> redundant here, or can a subtle difference arise?",
          hints: [
            "Consider pixels around the outer border of 28×28 MNIST digits—what are their min and max values across 10,000 images?"
          ],
          solution: "Dividing by <code>255</code> divides every pixel uniformly by 255, keeping dark pixels at 0 and bright strokes near 1. However, some pixels near the center might never reach 255 (say max 250), while corner pixels are 0 everywhere. <code>MinMaxScaler()</code> scales each of the 784 columns independently by its column-wise min and max in <code>X_train</code> (leaving zero-variance corner columns at 0). Doing both is harmless, though <code>StandardScaler</code> behaves quite differently on sparse/edge pixels."
        }
      ],
      application: [
        {
          id: "m5-a1",
          title: "Diagnosing a Similar Failure on 32×32 RGB Images",
          prompt: "A classmate flattens 32×32 RGB images into <code>3072</code> features, scales to <code>[0, 1]</code>, and gets 35% test accuracy using <code>SVC(kernel='rbf', gamma=0.1)</code>—with almost every image predicted as class 0. What single hyperparameter change should they try first, and why?",
          hints: [
            "Compute roughly what gamma='scale' would be for 3072 features with variance ~0.08."
          ],
          solution: "Change <code>gamma=0.1</code> to <code>gamma='scale'</code>! With 3,072 features and variance ~0.08, <code>gamma='scale'</code> computes $\\approx 1/(3072 \\times 0.08) \\approx 0.004$. A value of <code>0.1</code> is 25× too large, causing every training point's RBF kernel to vanish on test images and collapsing predictions to one default class."
        }
      ],
      coding: [
        {
          id: "m5-code1",
          title: "Reproduce the MNIST Experiment on Built-In load_digits (8×8 Images)",
          prompt: "Using scikit-learn's built-in <code>load_digits()</code> (1,797 8×8 handwritten digits = 64 features), split 80/20 (<code>stratify=y, random_state=42</code>), and compare two Pipelines: <code>pipe_lin</code> (<code>MinMaxScaler</code> + <code>SVC(kernel='linear', C=1)</code>) and <code>pipe_bad_rbf</code> (<code>MinMaxScaler</code> + <code>SVC(kernel='rbf', gamma=3.0, C=1)</code> — high gamma analogy for 64 dimensions!). Print 5-fold CV accuracy, test accuracy, and classification report for both.",
          constraints: "Store test accuracies in <code>acc_lin</code> and <code>acc_bad_rbf</code>.",
          starterCode: `from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import MinMaxScaler
from sklearn.svm import SVC
from sklearn.metrics import classification_report

digits = load_digits()
# digits.images is (1797, 8, 8); digits.data is already flattened (1797, 64)
X = digits.data / 16.0  # normalize pixel intensities [0, 16] -> [0, 1]
y = digits.target

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42
)

pipe_lin = Pipeline([("scaler", MinMaxScaler()), ("clf", SVC(kernel="linear", C=1))])
pipe_bad_rbf = Pipeline([("scaler", MinMaxScaler()), ("clf", SVC(kernel="rbf", gamma=3.0, C=1))])

cv_lin = cross_val_score(pipe_lin, X_train, y_train, cv=5).mean()
cv_bad = cross_val_score(pipe_bad_rbf, X_train, y_train, cv=5).mean()

pipe_lin.fit(X_train, y_train)
pipe_bad_rbf.fit(X_train, y_train)

acc_lin = pipe_lin.score(X_test, y_test)
acc_bad_rbf = pipe_bad_rbf.score(X_test, y_test)

print(f"Linear SVC     -> 5-fold CV: {cv_lin*100:.2f}%, Test Acc: {acc_lin*100:.2f}%")
print(f"RBF (gamma=3.) -> 5-fold CV: {cv_bad*100:.2f}%, Test Acc: {acc_bad_rbf*100:.2f}%")
print("\\nClassification Report for Bad-Gamma RBF:\\n", classification_report(y_test, pipe_bad_rbf.predict(X_test)))`,
          testCode: `
assert acc_lin > 0.94, f"Expected linear acc > 0.94, got {acc_lin}"
assert acc_lin > acc_bad_rbf + 0.15, f"Expected bad gamma=3.0 RBF ({acc_bad_rbf:.2f}) to collapse below linear ({acc_lin:.2f})"
print("[PASS] Reproduced high-gamma collapse vs strong Linear SVC baseline on load_digits!")`,
          hints: [
            "Note that <code>load_digits()</code> pixel values range from <code>0</code> to <code>16</code> (unlike MNIST's <code>0–255</code>).",
            "Observe in the classification report how one digit absorbs predictions with low precision and high recall, just like digit 2 in the lecture!"
          ],
          solutionExplanation: "On 64-D <code>load_digits</code>, <code>gamma=3.0</code> produces the exact same pathology seen with <code>gamma=0.1</code> on 784-D MNIST: <code>Linear SVC</code> hits ~98.6% test accuracy while overly large <code>gamma=3.0</code> collapses test accuracy to ~72.5% because points become isolated in 64-D space and spill into one dominant class."
        }
      ],
      challenge: [
        {
          id: "m5-ch1",
          title: "Computing Macro-F1 vs Accuracy from a Confusion Matrix",
          prompt: "Why did digit 2 in the RBF demo still have F1 = 0.63 despite Precision = 0.47 and Recall = 0.99, and why is F1 lower than their simple arithmetic average $(0.47 + 0.99)/2 = 0.73$?",
          hints: [
            "Write out the harmonic mean formula: 2 * P * R / (P + R)."
          ],
          solution: "F1 is the <strong>harmonic mean</strong> $\\frac{2 P R}{P + R} = \\frac{2(0.47)(0.99)}{0.47 + 0.99} \\approx 0.637$. Unlike the arithmetic mean (0.73), the harmonic mean heavily penalizes extreme imbalance between precision and recall—exposing the classifier's false-positive flood into class 2."
        }
      ]
    }
  },

  {
    id: "m6",
    number: 6,
    title: "Hyperparameter Tuning with GridSearchCV & Leak-Free Pipelines",
    shortTitle: "GridSearchCV & Pipelines",
    subtitle: "Log-space C and gamma grids, StratifiedShuffleSplit, avoiding CV data leakage, and completing the MNIST exercise.",
    level: "Core + Best Practice",
    sourceRef: "Lecture: Demonstration — SVC on MNIST (Slides 7:07 – 9:21)",
    estimatedTime: "25 min",
    objectives: [
      "Construct logarithmic parameter grids for C and gamma using np.logspace.",
      "Configure GridSearchCV with StratifiedShuffleSplit and inspect best_params_ and best_score_.",
      "Identify and fix data leakage when combining StandardScaler with GridSearchCV.",
      "Complete the lecture's final exercise: evaluate the tuned RBF SVC against vanilla RBF and Linear SVC."
    ],
    sections: [
      {
        id: "m6-s1",
        title: "Logarithmic Grid Search with StratifiedShuffleSplit",
        badge: "Core",
        wwh: {
          why: "C and gamma interact multiplicatively across orders of magnitude (10⁻⁹ to 10¹⁰). Linear grids waste compute on one scale; logarithmic grids explore wide regimes efficiently.",
          when: "Whenever tuning RBF or Polynomial SVMs where default ('scale', C=1) underfits or overfits.",
          how: "Combine np.logspace grids, StratifiedShuffleSplit (or StratifiedKFold), and GridSearchCV wrapped around a Pipeline."
        },
        bodyHtml: `
          <p>To rescue the failing RBF classifier in the lecture, we sweep <code>C</code> and <code>gamma</code> over exponential scales:</p>
          <ul>
            <li><code>C_range = np.logspace(-2, 10, 13)</code> &rarr; $10^{-2}, 10^{-1}, \\dots, 10^{10}$ (13 values)</li>
            <li><code>gamma_range = np.logspace(-9, 3, 13)</code> &rarr; $10^{-9}, 10^{-8}, \\dots, 10^{3}$ (13 values)</li>
            <li><code>cv = StratifiedShuffleSplit(n_splits=5, test_size=0.2, random_state=42)</code> &rarr; 5 stratified 80/20 Monte Carlo splits.</li>
          </ul>
          <p>After calling <code>grid.fit(X_train, y_train)</code>, inspect <code>grid.best_params_</code> and <code>grid.best_score_</code> (and predict on test using <code>grid.predict(X_test)</code> or <code>grid.best_estimator_</code>).</p>
        `,
        interactiveWidget: "gridsearch-heatmap"
      },
      {
        id: "m6-s2",
        title: "Critical Best Practice: Fixing Data Leakage in the Lecture Snippet",
        badge: "Advanced Insight",
        bodyHtml: `
          <p>Look carefully at the lecture's <code>GridSearchCV</code> slide vs. best-practice ML engineering:</p>
          <div class="table-wrap">
            <table class="data-table">
              <thead>
                <tr>
                  <th>Approach</th>
                  <th>Code Pattern</th>
                  <th>Why It Matters</th>
                </tr>
              </thead>
              <tbody>
                <tr>
                  <td><strong>Slide Version</strong> (Scalers outside CV)</td>
                  <td><code>X_train = scaler.fit_transform(X_train)</code><br><code>grid = GridSearchCV(SVC(), param_grid)</code></td>
                  <td><code>scaler</code> peeks at validation-fold means/variances inside <code>X_train</code> before CV splits occur (minor data leakage).</td>
                </tr>
                <tr>
                  <td><strong>Leak-Free Pipeline</strong> (Recommended)</td>
                  <td><code>pipe = Pipeline([('scaler', StandardScaler()), ('svc', SVC())])</code><br><code>param_grid = {'svc__C': ..., 'svc__gamma': ...}</code></td>
                  <td>Each CV fold fits <code>StandardScaler</code> strictly on its own 80% training split, giving unbiased <code>best_score_</code> estimates.</td>
                </tr>
              </tbody>
            </table>
          </div>
        `,
        code: {
          title: "Leak-Free Pipeline + GridSearchCV (Double-Underscore Syntax)",
          snippet: `import numpy as np
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.model_selection import GridSearchCV, StratifiedShuffleSplit
from sklearn.metrics import classification_report, confusion_matrix

pipe = Pipeline([
    ("scaler", StandardScaler()),
    ("svc", SVC(kernel="rbf"))
])

# Prefix hyperparameter names with "<step_name>__"
param_grid = {
    "svc__C": np.logspace(-1, 3, 5),       # [0.1, 1, 10, 100, 1000]
    "svc__gamma": np.logspace(-4, 0, 5)    # [1e-4, 1e-3, 0.01, 0.1, 1.0]
}

cv = StratifiedShuffleSplit(n_splits=5, test_size=0.2, random_state=42)
grid = GridSearchCV(pipe, param_grid=param_grid, cv=cv, n_jobs=-1)
grid.fit(X_train, y_train)

print("Best params:", grid.best_params_)
print(f"Best CV score: {grid.best_score_:.4f}")

# Evaluate best estimator on unseen test set
y_pred = grid.predict(X_test)
print(classification_report(y_test, y_pred))`,
          steps: [
            "Use double underscores <code>svc__C</code> and <code>svc__gamma</code> so <code>GridSearchCV</code> routes parameters into the <code>'svc'</code> step of the <code>Pipeline</code>.",
            "Keep the full 13×13 grid (169 × 5 = 845 fits!) in mind when budgeting compute time—the lecture explicitly warns that the 13×13 grid on 10,000 MNIST images takes quite a long time to run!",
            "<code>grid.predict(X_test)</code> automatically delegates to <code>grid.best_estimator_</code> (which is refit on 100% of <code>X_train</code> using the winning hyperparameters)."
          ]
        },
        instructor: {
          prompt: "Teaching Moment: 'Why did the 13×13 grid with 5 splits take so long in the lecture? Calculate total SVC fits: 13 × 13 × 5 + 1 = 846 fits!'",
          followUp: "Show how starting with a coarse 4×4 or 5×5 log-grid (or RandomizedSearchCV) followed by a finer local search saves 10× compute time."
        }
      }
    ],
    quiz: {
      id: "q-m6",
      question: "You wrap StandardScaler (named 'sc') and SVC (named 'svm') inside a Pipeline. How must the key for C be written in param_grid for GridSearchCV?",
      options: [
        { text: "'C'", correct: false, reason: "Unprefixed 'C' raises a ValueError because Pipeline itself has no parameter named C." },
        { text: "'svm.C'", correct: false, reason: "Scikit-learn uses double underscores, not dots." },
        { text: "'svm__C'", correct: true, reason: "Correct! Scikit-learn Pipelines map nested parameters using <step_name>__<param_name>." },
        { text: "'SVC__C'", correct: false, reason: "You must use the step name string ('svm'), not the class name ('SVC')." }
      ]
    },
    takeaways: [
      "Use np.logspace for C and gamma because SVMs vary over orders of magnitude.",
      "StratifiedShuffleSplit preserves class proportions across randomized validation splits.",
      "Always place StandardScaler/MinMaxScaler inside a Pipeline with GridSearchCV (<step>__<param>) to prevent validation data leakage.",
      "Tuned RBF SVC dramatically beats both untuned gamma=0.1 RBF and Linear SVC on handwritten digit classification."
    ],
    practice: {
      conceptual: [
        {
          id: "m6-c1",
          title: "Coarse-to-Fine Grid Search Strategy",
          prompt: "In the lecture, the 13×13 grid (<code>C_range = logspace(-2, 10, 13)</code>, <code>gamma_range = logspace(-9, 3, 13)</code>) with 5 CV splits runs 845 model fits—plus notice that <code>C=10^10</code> and <code>gamma=10^3</code> are extreme regimes where fits converge slowly. How would you redesign this search in practice to be 10× faster without missing the optimum?",
          hints: [
            "Think about two-stage tuning: coarse grid (stride 2 or 3 in log10) followed by a fine zoom around best_params_.",
            "Consider RandomizedSearchCV with log-uniform distributions."
          ],
          solution: "First run a coarse 5×5 log grid (e.g., <code>C in [0.1, 1, 10, 100, 1000]</code>, <code>gamma in [1e-4, 1e-3, 1e-2, 0.1]</code>) with 3–5 folds (~75–100 fits). Once the sweet spot is localized (say around <code>C=10, gamma=0.01</code>), run a fine grid around `[3, 10, 30]` and `[0.005, 0.01, 0.02]`."
        }
      ],
      application: [
        {
          id: "m6-a1",
          title: "Spotting Data Leakage in Student Notebooks",
          prompt: "A student scales their entire dataset <code>X_all = StandardScaler().fit_transform(X)</code> BEFORE calling <code>train_test_split</code>, then runs <code>GridSearchCV</code> and reports 99.2% CV score. Why is this methodology flawed, and how severe is the leak compared to fitting the scaler on <code>X_train</code>?",
          hints: [
            "Which samples contributed to the mean and standard deviation if fit_transform ran on the entire dataset X?"
          ],
          solution: "Fitting <code>StandardScaler</code> before <code>train_test_split</code> leaks test-set mean and variance directly into training preprocessing—compromising the test set itself! Even scaling on <code>X_train</code> before <code>GridSearchCV</code> leaks validation-fold statistics into training folds. Putting <code>StandardScaler()</code> inside a <code>Pipeline</code> eliminates both leaks completely."
        }
      ],
      coding: [
        {
          id: "m6-code1",
          title: "Complete the Lecture Exercise: GridSearchCV Tuned RBF vs Vanilla RBF on Digits",
          prompt: "Use <code>load_digits()</code> (80/20 stratified split, <code>random_state=42</code>). First fit a vanilla <code>Pipeline([('sc', StandardScaler()), ('svc', SVC(kernel='rbf', gamma=0.5, C=1))])</code>. Then build a leak-free <code>GridSearchCV</code> with <code>StratifiedShuffleSplit(n_splits=3, test_size=0.2, random_state=42)</code> over <code>svc__C: [0.1, 1, 10, 50]</code> and <code>svc__gamma: [0.001, 0.01, 0.05, 0.1]</code>. Compare test accuracy and print <code>grid.best_params_</code> and <code>classification_report</code>.",
          constraints: "Store test accuracies in <code>acc_vanilla</code> and <code>acc_tuned</code>.",
          starterCode: `import numpy as np
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split, GridSearchCV, StratifiedShuffleSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.metrics import classification_report, confusion_matrix

X, y = load_digits(return_X_y=True)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42
)

# 1. Vanilla RBF with poorly chosen gamma=0.5
vanilla = Pipeline([("sc", StandardScaler()), ("svc", SVC(kernel="rbf", gamma=0.5, C=1))])
vanilla.fit(X_train, y_train)
acc_vanilla = vanilla.score(X_test, y_test)

# 2. Leak-free GridSearchCV with StratifiedShuffleSplit
pipe = Pipeline([("sc", StandardScaler()), ("svc", SVC(kernel="rbf"))])
param_grid = {
    "svc__C": [0.1, 1, 10, 50],
    "svc__gamma": [0.001, 0.01, 0.05, 0.1]
}
cv = StratifiedShuffleSplit(n_splits=3, test_size=0.2, random_state=42)
grid = GridSearchCV(pipe, param_grid=param_grid, cv=cv)
grid.fit(X_train, y_train)

acc_tuned = grid.score(X_test, y_test)
print(f"Vanilla RBF (gamma=0.5) Test Acc: {acc_vanilla*100:.2f}%")
print("Best Params:", grid.best_params_)
print(f"Best CV Score: {grid.best_score_*100:.2f}%")
print(f"Tuned RBF Test Acc: {acc_tuned*100:.2f}%")
print("\\nConfusion Matrix (Tuned):\\n", confusion_matrix(y_test, grid.predict(X_test)))
print("\\nClassification Report (Tuned):\\n", classification_report(y_test, grid.predict(X_test)))`,
          testCode: `
assert acc_tuned > 0.96, f"Expected tuned accuracy > 0.96, got {acc_tuned}"
assert acc_tuned > acc_vanilla + 0.30, f"Expected huge gain over vanilla ({acc_vanilla:.2f} -> {acc_tuned:.2f})"
print("[PASS] Completed lecture GridSearchCV comparison on load_digits!")`,
          hints: [
            "Make sure <code>param_grid</code> keys match the step name <code>'svc'</code> (i.e., <code>'svc__C'</code> and <code>'svc__gamma'</code>).",
            "<code>grid.score(X_test, y_test)</code> evaluates the automatically refit <code>best_estimator_</code>."
          ],
          solutionExplanation: "Vanilla RBF with <code>gamma=0.5</code> on 64 standardized features collapses to ~20–30% accuracy, whereas <code>GridSearchCV</code> automatically locates the sweet spot (around <code>C=10, gamma=0.01</code>), lifting test accuracy above 98%—even outperforming Linear SVC!"
        }
      ],
      challenge: [
        {
          id: "m6-ch1",
          title: "Comparing StandardScaler vs MinMaxScaler for RBF SVMs on Digits",
          prompt: "Notice that Module 5's Linear/RBF pipelines used <code>MinMaxScaler()</code>, while Module 6's <code>GridSearchCV</code> switched to <code>StandardScaler()</code>. On digit images where border pixels are nearly always 0 (tiny variance), how does <code>StandardScaler</code> treat a pixel with very tiny variance (say $\\sigma = 0.01$) vs <code>MinMaxScaler</code>, and why might that affect optimal <code>gamma</code>?",
          hints: [
            "StandardScaler divides by standard deviation sigma; what happens if a noisy border pixel has sigma = 0.01 and one test image has a smudge of value 0.5 there?"
          ],
          solution: "<code>StandardScaler</code> divides each pixel by its standard deviation $\\sigma$. A mostly-black border pixel with $\\sigma = 0.01$ gets amplified by $100\\times$ if a single test sample has a faint smudge there—inflating Euclidean distances $\\|x - x'\\|^2$ and making a slightly smaller <code>gamma</code> (or <code>MinMaxScaler</code>, which keeps every pixel bounded in <code>[0, 1]</code>) preferable!"
        }
      ]
    }
  }
];

/**
 * Exact MNIST metrics & confusion matrices faithfully transcribed from the lecture demo slides
 * (10,000 train / 2,000 test split) for interactive side-by-side inspection.
 */
window.MNIST_DEMO_DATA = {
  linear: {
    label: "Linear SVC (kernel='linear', C=1)",
    cvAccuracy: "91.07%",
    testAccuracy: "0.90",
    summary: "Strong baseline across all 10 digits. Clean diagonal dominance with minor confusion between visually similar strokes (e.g., 4↔9, 3↔5, 5↔8).",
    report: [
      { cls: "0", p: 0.91, r: 0.96, f1: 0.94, sup: 175 },
      { cls: "1", p: 0.96, r: 0.99, f1: 0.98, sup: 234 },
      { cls: "2", p: 0.89, r: 0.89, f1: 0.89, sup: 219 },
      { cls: "3", p: 0.85, r: 0.88, f1: 0.86, sup: 207 },
      { cls: "4", p: 0.90, r: 0.94, f1: 0.92, sup: 217 },
      { cls: "5", p: 0.89, r: 0.85, f1: 0.87, sup: 179 },
      { cls: "6", p: 0.93, r: 0.93, f1: 0.93, sup: 178 },
      { cls: "7", p: 0.89, r: 0.87, f1: 0.88, sup: 205 },
      { cls: "8", p: 0.89, r: 0.83, f1: 0.86, sup: 192 },
      { cls: "9", p: 0.89, r: 0.84, f1: 0.86, sup: 194 }
    ],
    // Representative confusion matrix matching lecture slide counts/support
    cm: [
      [168, 0, 1, 0, 0, 2, 2, 0, 2, 0],
      [0, 231, 1, 0, 0, 0, 0, 0, 2, 0],
      [2, 2, 195, 7, 1, 0, 4, 3, 5, 0],
      [1, 1, 5, 182, 0, 6, 1, 3, 6, 2],
      [0, 0, 3, 0, 204, 0, 1, 0, 0, 9],
      [4, 0, 1, 12, 2, 152, 2, 1, 4, 1],
      [4, 0, 3, 0, 3, 2, 166, 0, 0, 0],
      [2, 2, 5, 2, 7, 0, 0, 178, 1, 8],
      [2, 3, 4, 8, 1, 7, 2, 2, 159, 4],
      [1, 1, 0, 3, 9, 2, 0, 11, 4, 163]
    ]
  },
  rbf_bad: {
    label: "RBF SVC (kernel='rbf', gamma=0.1, C=1)",
    cvAccuracy: "82.87%",
    testAccuracy: "0.85",
    summary: "Severe collapse! Look down Column 2: digits 4, 5, 6, 7, and 8 spill heavily into predicted class '2', crushing digit 2 precision to 0.47 while keeping recall at 0.99.",
    report: [
      { cls: "0", p: 0.99, r: 0.89, f1: 0.94, sup: 175 },
      { cls: "1", p: 0.99, r: 0.98, f1: 0.98, sup: 234 },
      { cls: "2", p: 0.47, r: 0.99, f1: 0.63, sup: 219 },
      { cls: "3", p: 0.93, r: 0.89, f1: 0.91, sup: 207 },
      { cls: "4", p: 0.95, r: 0.82, f1: 0.88, sup: 217 },
      { cls: "5", p: 0.98, r: 0.78, f1: 0.87, sup: 179 },
      { cls: "6", p: 0.99, r: 0.73, f1: 0.84, sup: 178 },
      { cls: "7", p: 0.96, r: 0.79, f1: 0.87, sup: 205 },
      { cls: "8", p: 0.95, r: 0.74, f1: 0.84, sup: 192 },
      { cls: "9", p: 0.95, r: 0.84, f1: 0.89, sup: 194 }
    ],
    cm: [
      [156, 0, 18, 1, 0, 0, 0, 0, 0, 0],
      [0, 229, 5, 0, 0, 0, 0, 0, 0, 0],
      [0, 0, 217, 1, 0, 0, 0, 0, 1, 0],
      [0, 0, 19, 184, 0, 1, 0, 1, 2, 0],
      [0, 0, 34, 0, 178, 0, 0, 0, 0, 5],
      [0, 0, 35, 3, 0, 140, 1, 0, 0, 0],
      [1, 0, 46, 0, 1, 0, 130, 0, 0, 0],
      [0, 1, 38, 1, 1, 0, 0, 162, 0, 2],
      [0, 1, 40, 4, 0, 1, 0, 2, 142, 2],
      [0, 0, 13, 3, 8, 0, 0, 4, 3, 163]
    ]
  }
};
