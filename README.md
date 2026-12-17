# Task 5 – Decision Trees & Random Forests · Heart Disease Prediction

**Elevate Labs – AI & ML Internship** | Tools: Scikit-learn · Graphviz · Pandas · Matplotlib

Tree-based models for **classification** (heart disease yes/no) and **regression** (house prices): a decision tree that is visualised with Graphviz, an analysis of overfitting and tree depth, a random forest comparison, feature-importance interpretation and (nested) cross-validation.

---

## 📁 Repository structure

```
decision-trees-random-forests-heart-disease/
├── README.md                          <- you are here
├── requirements.txt
├── .gitignore
├── data/
│   ├── heart.csv                      <- Heart Disease (Cleveland), 303 patients x 13 features
│   └── housing.csv                    <- California Housing (same data as Task 3, for the regression extension)
├── notebooks/
│   └── decision_trees_random_forests.ipynb   <- main deliverable: code + outputs + explanations (already executed)
├── src/
│   └── decision_trees_random_forests.py      <- same pipeline as a standalone script
├── images/                            <- 13 plots (EDA, overfitting curve, Graphviz trees, ROC, importance, CV, regression)
├── results/                           <- metrics, CV summary, feature importances, best params (CSV/JSON)
│   └── trees/                         <- Graphviz .dot source of the trees
└── docs/
    └── interview_answers.md           <- answers to the 8 interview questions
```

## ▶️ How to run

```bash
git clone <your-repo-url>
cd decision-trees-random-forests-heart-disease
pip install -r requirements.txt

# Graphviz *program* (needed only to render the tree PNGs; the Python package is in requirements.txt)
#   Ubuntu/Debian: sudo apt install graphviz     macOS: brew install graphviz
#   Windows:       winget install graphviz   (or download the installer; tick "add to PATH")

# Option A – notebook (recommended)
jupyter notebook notebooks/decision_trees_random_forests.ipynb

# Option B – script (regenerates every plot in images/ and every file in results/; takes ~2 min on one CPU core)
python src/decision_trees_random_forests.py
```
Without the Graphviz program everything still runs: the `.dot` files are saved and the matplotlib tree plot is used instead.

## 📊 Dataset

Heart Disease (Cleveland, UCI): 303 patients, 13 features (age, sex, chest-pain type `cp`, resting BP, cholesterol, fasting blood sugar, resting ECG, max heart rate `thalach`, exercise angina `exang`, ST depression `oldpeak`, ST slope, vessels `ca`, thalassemia `thal`). The CSV is a public copy of the UCI data.

Two data issues were found and handled:
- **1 duplicate row** → removed (302 patients remain) so that no patient appears in both train and test.
- **The `target` column is reversed** relative to its documentation: the `target = 0` group has the *lower* max heart rate, *higher* ST depression and more angina, i.e. it is the diseased group. A check in the notebook proves it and creates `disease = 1 − target` (1 = disease present = positive class).

## 🔧 What was done (same order as the task's mini guide)

1. **Data analysis** – class balance, numeric distributions, disease rate per category, correlations.
2. **Stratified 80/20 split** (241 train / 61 test, `random_state=42`). No scaling needed for trees.
3. **Decision tree + visualisation** – unrestricted tree, then plotted with matplotlib *and* Graphviz.
4. **Overfitting analysis** – accuracy vs `max_depth` (train vs CV) and cost-complexity pruning.
5. **Tuning** – grid search (criterion gini/entropy, depth, leaf size, `ccp_alpha`) with repeated CV on the training set only.
6. **Random forest** – default and tuned, OOB score, effect of the number of trees.
7. **Feature importance** – tree, forest (impurity) and permutation importance averaged over CV folds.
8. **Cross-validation** – repeated 5-fold CV on all patients; tuned models use **nested CV** (no optimistic bias).
9. **Regression extension** – decision tree / random forest regressors vs the linear regression of Task 3.

## 📈 Results

### Test set (61 patients)

| Model | Train acc | Test acc | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|---|---|
| Decision Tree (unrestricted) | 1.000 | 0.689 | 0.667 | 0.643 | 0.655 | 0.685 |
| Decision Tree (tuned) | 0.855 | 0.803 | 0.864 | 0.679 | 0.760 | 0.833 |
| Random Forest (default) | 1.000 | 0.803 | 0.808 | 0.750 | 0.778 | 0.899 |
| Random Forest (tuned) | 0.917 | 0.787 | 0.800 | 0.714 | 0.755 | 0.911 |

### Repeated cross-validation (all 302 patients; tuned models = nested CV)

| Model | CV accuracy | ± std | CV recall | CV ROC-AUC |
|---|---|---|---|---|
| Decision Tree (unrestricted) | 0.755 | 0.048 | 0.714 | 0.752 |
| Decision Tree (tuned) | 0.799 | 0.054 | 0.710 | 0.847 |
| Random Forest (default) | 0.818 | 0.051 | 0.757 | 0.912 |
| **Random Forest (tuned)** | **0.829** | 0.059 | 0.760 | **0.916** |

> With only 61 test patients, one patient = 1.6 accuracy points, so the three better models are indistinguishable on test accuracy. The cross-validated numbers (10 folds, all patients) give the reliable ranking: **unrestricted tree < tuned tree < random forest**, most clearly in ROC-AUC.

### The tuned decision tree (Graphviz)
![tuned tree](images/06_tuned_tree_graphviz.png)

### Overfitting vs depth
![overfitting](images/04_overfitting_depth_and_pruning.png)

The unrestricted tree (depth 11, 44 leaves) scores 100 % on train but 68.9 % on test; the tuned tree (depth 5, 14 leaves) has a train–test gap of only 5 points.

### Feature importance
![importance](images/11_feature_importance.png)

`ca`, `thal` and `cp` are the most important features (then `oldpeak`); `fbs`, `chol` and `trestbps` add almost nothing. Impurity importance overstates `thalach` (3rd by impurity, ≈ 0 by permutation) because it favours continuous features.

### Regression extension (California Housing, same split as Task 3)

| Model | Test R² | Test MAE |
|---|---|---|
| Linear Regression (Task 3) | 0.608 | $45,917 |
| Decision Tree (unrestricted) | 0.596 | $42,171 |
| Decision Tree (tuned) | 0.718 | $36,557 |
| **Random Forest** | **0.787** | **$31,017** |

## 🧠 Key takeaways
- An unrestricted tree memorises the training data; limiting depth/leaf size or pruning cuts the overfitting gap from 31 to 5 points.
- A random forest is the most reliable model (best CV accuracy and a much better ROC-AUC) at the cost of interpretability.
- Always validate the labels: the reversed `target` column would have silently flipped every precision/recall.
- Use cross-validation, not a 61-patient test set, to compare models.

## ⚠️ Limitations
Small dataset (302 patients); recall at the default 0.5 threshold is only ≈ 0.7 (a screening tool would lower the threshold, as in Task 4); the coded values of `cp`/`thal` are not documented clearly, so the importances are interpreted at feature level only.

## 🎤 Interview questions
Answers to all 8 questions are in [`docs/interview_answers.md`](docs/interview_answers.md).

## 👤 Author
**Paras Kosambe** · [GitHub](https://github.com/paraskosambe-web) · [LinkedIn](https://www.linkedin.com/in/paras-kosambe)
