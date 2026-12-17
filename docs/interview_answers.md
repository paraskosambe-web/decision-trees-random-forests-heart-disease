# Interview Questions – Answers (Task 5: Decision Trees & Random Forests)

Short, interview-ready answers with numbers from *this* project (Heart Disease, 302 patients after removing 1 duplicate, stratified 80/20 split, `random_state=42`; positive class = disease).

---

## 1. How does a decision tree work?

A decision tree repeatedly asks yes/no questions about one feature (`feature <= threshold`) and sends each sample down the matching branch until it reaches a **leaf**. Training is **greedy and recursive**: at every node it tries all features and thresholds, picks the split that makes the child nodes **purest** (largest drop in Gini/entropy; for regression, the largest drop in squared error), and repeats on each child until a stopping rule is hit (pure node, `max_depth`, `min_samples_leaf`, …). A prediction is the **majority class** of the leaf (or the **mean** target for regression).

*Here:* the tuned tree's first question is `thal <= 2.5` (241 patients: 131 healthy / 110 diseased). The left branch (145 patients) is 76 % healthy, the right branch (96 patients) is 78 % diseased; deeper down, one leaf (`thal <= 2.5`, `ca <= 0.5`, `thalach > 160.5`, `age <= 55.5`) holds 42 patients, all healthy.

## 2. What is entropy and information gain?

- **Entropy** measures the impurity (disorder) of a node: `H = −Σ pᵢ · log₂(pᵢ)`. It is 0 for a pure node and 1 (for two classes) when the classes are 50/50.
- **Gini impurity** is the common alternative: `G = 1 − Σ pᵢ²` (cheaper to compute, usually gives almost the same tree).
- **Information gain** = entropy of the parent − weighted average entropy of the children. The tree picks the split with the highest gain.

*Here (root split `thal <= 2.5`):* parent entropy = 0.995; children = 0.797 (145 patients) and 0.758 (96 patients); weighted child entropy = 0.782; **information gain = 0.995 − 0.782 ≈ 0.21 bits**. No other feature/threshold gave a larger gain, so it became the root.

## 3. How is a random forest better than a single tree?

A single deep tree has **high variance**: it fits the noise of its training sample, so small changes in the data give a very different tree. A random forest trains many trees on different **bootstrap samples** and, at every split, only lets each tree look at a **random subset of features**. This makes the trees different from each other (decorrelated); **averaging/voting their predictions cancels out much of the variance**, with little increase in bias.

*Here (repeated 5-fold CV on all patients):* single unrestricted tree accuracy **0.755** / ROC-AUC 0.752; tuned tree 0.799 / 0.847; random forest **0.818–0.829** / ROC-AUC **0.912–0.916**. On the regression extension the forest reached R² = **0.79** vs 0.72 for the best single tree.

## 4. What is overfitting and how do you prevent it?

Overfitting = the model memorises the training data (including noise) and fails on new data: **high train score, much lower test score**. An unrestricted tree can always reach 100 % train accuracy by growing a leaf for every patient.
*Here:* the unrestricted tree (depth 11, 44 leaves) scored **100 % on train but 68.9 % on test** (a 31-point gap). The tuned tree (depth 5, 14 leaves) has a gap of only 5 points and 80.3 % test accuracy.

Prevention: limit `max_depth`, raise `min_samples_leaf` / `min_samples_split`, **prune** (`ccp_alpha`), use an **ensemble** (random forest), collect more data, remove noisy features, and always choose hyper-parameters with **cross-validation** (never on the test set).

## 5. What is bagging?

**Bagging = Bootstrap AGGregatING.** Draw many bootstrap samples (random samples of the training set *with replacement*, the same size as the original), train one model on each, and combine them by **majority vote** (classification) or **averaging** (regression). It mainly reduces variance. Each bootstrap sample contains only ≈ 63 % of the unique rows, so the remaining ≈ 37 % of rows ("out-of-bag", OOB) can be used as a free validation set for that tree. A random forest = bagging of decision trees + random feature subsets at each split.
*Here:* the default forest's OOB accuracy was **0.813**, close to its CV and test accuracy.

## 6. How do you visualise a decision tree?

1. `sklearn.tree.plot_tree(model, feature_names=…, class_names=…, filled=True)` – matplotlib, no extra install.
2. `sklearn.tree.export_graphviz(...)` → `.dot` text → render with **Graphviz** (`graphviz.Source(dot).render(format="png")`) – the cleanest picture (used for `images/06_tuned_tree_graphviz.png`). Needs the Graphviz program installed.
3. `sklearn.tree.export_text(model)` – the tree as plain if/else rules.
4. Third-party: `dtreeviz`.

Each node shows the split rule, impurity (gini/entropy), number of samples, class counts (`value`) and the majority class; colour intensity shows how pure the node is. For big trees, limit the display with `max_depth` (we show only the top 3 levels of the 44-leaf unrestricted tree).

## 7. How do you interpret feature importance?

- **Impurity-based importance** (`feature_importances_`): the total impurity reduction brought by splits on that feature, normalised to sum to 1. Fast, but computed on the training data and **biased towards continuous / high-cardinality features**; correlated features split the credit.
- **Permutation importance**: shuffle one feature on held-out data and measure the **drop in score**; model-agnostic and more reliable (we averaged it over 10 CV folds, scoring ROC-AUC).

Importance says *how much the model uses a feature*, not whether the effect is positive/negative and **not causation**.
*Here:* the tree and the forest both put `thal`, `cp`, `ca`, `oldpeak`, `thalach` on top, and permutation importance confirms `ca` (0.045), `thal` (0.042) and `cp` (0.034) as the most useful. But `thalach` is 3rd by impurity (0.12) and only 0.004 by permutation – its apparent importance is inflated because it is continuous and overlaps with other features. `fbs`, `chol` and `trestbps` contribute ≈ 0.

## 8. What are the pros/cons of random forests?

**Pros:** high accuracy out of the box; far less overfitting than one tree; handles non-linear relationships and interactions; works with mixed feature types and needs no scaling; robust to outliers and collinearity; built-in OOB error estimate; gives feature importances; few hyper-parameters to tune.

**Cons:** less interpretable than a single tree (hundreds of trees, no simple rules); slower and more memory-hungry to train and predict; impurity importance is biased; probabilities are not perfectly calibrated; **cannot extrapolate** beyond the range of the training targets (regression); can still overfit very noisy data; usually not better than boosting/linear models on some problems (e.g. sparse high-dimensional text).
