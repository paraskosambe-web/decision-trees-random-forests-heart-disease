"""
Task 5 - Decision Trees and Random Forests (Elevate Labs AI & ML Internship)
Heart disease classification (+ a regression extension on the housing data).

Run from the repo root:   python src/decision_trees_random_forests.py
Outputs: images/*.png and results/*
"""

# ======================================================================
# SETUP
# ======================================================================
import warnings, json
warnings.filterwarnings("ignore")
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
if "get_ipython" not in globals():          # running as a plain script -> no GUI backend
    matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sklearn.model_selection import (train_test_split, StratifiedKFold, RepeatedStratifiedKFold,
                                     cross_val_score, cross_validate, GridSearchCV)
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor, plot_tree, export_graphviz
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.inspection import permutation_importance
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score, roc_auc_score,
                             roc_curve, confusion_matrix, mean_absolute_error, mean_squared_error, r2_score)

# ---- paths (work from the notebook, from the repo root, or from src/) ----
try:
    ROOT = Path(__file__).resolve().parents[1]
except NameError:
    ROOT = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
DATA, HOUSING = ROOT / "data" / "heart.csv", ROOT / "data" / "housing.csv"
IMG, RES = ROOT / "images", ROOT / "results"
TREES = RES / "trees"
for p in (IMG, RES, TREES): p.mkdir(parents=True, exist_ok=True)

RS = 42                                     # one random seed everywhere -> reproducible
CLASS_NAMES = ["No disease", "Disease"]
BLUE, RED, GREEN, ORANGE, PURPLE = "#4C72B0", "#C44E52", "#2E8B57", "#DD8452", "#8172B2"
plt.rcParams.update({"figure.dpi": 100, "axes.grid": True, "grid.alpha": 0.3,
                     "axes.spines.top": False, "axes.spines.right": False})

def save(fig, name):
    fig.tight_layout()
    fig.savefig(IMG / name, dpi=150, bbox_inches="tight")
    plt.show()
    plt.close(fig)

# ======================================================================
# LOAD
# ======================================================================
# Heart Disease (Cleveland) dataset: 303 patients, 13 clinical features
df = pd.read_csv(DATA)
print("Shape:", df.shape)
print("Missing values:", int(df.isna().sum().sum()), "| duplicate rows:", int(df.duplicated().sum()))

# Duplicate rows would land in BOTH train and test and inflate the scores -> drop them
df = df.drop_duplicates().reset_index(drop=True)
print("Shape after removing duplicates:", df.shape)

data_dictionary = pd.Series({
    "age": "age in years", "sex": "1 = male, 0 = female", "cp": "chest pain type (coded 0-3)",
    "trestbps": "resting blood pressure (mm Hg)", "chol": "serum cholesterol (mg/dl)",
    "fbs": "fasting blood sugar > 120 mg/dl (1 = yes)", "restecg": "resting ECG result (coded 0-2)",
    "thalach": "maximum heart rate achieved", "exang": "exercise-induced angina (1 = yes)",
    "oldpeak": "ST depression induced by exercise", "slope": "slope of the peak-exercise ST segment (coded 0-2)",
    "ca": "number of major vessels (0-4) coloured by fluoroscopy", "thal": "thalassemia test result (coded)",
    "target": "diagnosis column (see next step: its meaning is reversed!)"}, name="meaning")
print("\nData dictionary:")
print(data_dictionary.to_string())
print("\nFirst rows:")
print(df.head())
print("\nSummary statistics:")
print(df.describe().T.round(2))

# ======================================================================
# TARGET
# ======================================================================
# IMPORTANT sanity check. In this CSV the column `target` is documented as "1 = disease", but the data says
# otherwise. Compare clinical signs between the two groups:
check = df.groupby("target")[["thalach", "oldpeak", "exang", "ca", "age"]].mean().round(2)
check.index = [f"target = {i}" for i in check.index]
print(check)

# Clinically, patients WITH heart disease have: lower max heart rate (thalach), more ST depression (oldpeak),
# more exercise angina (exang) and more blocked vessels (ca).
group0_is_sicker = (check.loc["target = 0", "oldpeak"] > check.loc["target = 1", "oldpeak"] and
                    check.loc["target = 0", "thalach"] < check.loc["target = 1", "thalach"] and
                    check.loc["target = 0", "exang"] > check.loc["target = 1", "exang"])
print("\nGroup target=0 shows the clinical signs of disease:", group0_is_sicker)
assert group0_is_sicker

# -> create an unambiguous label:  disease = 1 (heart disease present), 0 (absent)
df["disease"] = 1 - df["target"]
df = df.drop(columns="target")
feature_cols = [c for c in df.columns if c != "disease"]
print("\nClass counts (disease = positive class):")
print(df["disease"].map({0: "No disease", 1: "Disease"}).value_counts())
print(f"Disease rate: {df['disease'].mean():.1%}  -> classes are nearly balanced, so plain accuracy is a fair metric")

# ======================================================================
# EDA1
# ======================================================================
# ---------- Data analysis 1: class balance and numeric features ----------
numeric_cols = ["age", "trestbps", "chol", "thalach", "oldpeak"]
fig, ax = plt.subplots(2, 3, figsize=(16, 8))
counts = df["disease"].value_counts().sort_index()
ax[0, 0].bar(CLASS_NAMES, counts.values, color=[GREEN, RED])
for i, v in enumerate(counts.values): ax[0, 0].text(i, v + 2, f"{v} ({v/len(df):.0%})", ha="center")
ax[0, 0].set(title="Class balance", ylabel="patients", ylim=(0, 190))
for a, col in zip(ax.flat[1:], numeric_cols):
    a.hist(df.loc[df.disease == 0, col], bins=18, alpha=0.65, color=GREEN, label="No disease")
    a.hist(df.loc[df.disease == 1, col], bins=18, alpha=0.65, color=RED, label="Disease")
    a.set(title=col, ylabel="patients"); a.legend(fontsize=8)
save(fig, "01_eda_class_and_numeric.png")

print("Mean of each numeric feature by class:")
print(df.groupby("disease")[numeric_cols].mean().round(2).rename(index={0: "No disease", 1: "Disease"}))
print("\nOutliers (|z| > 3):", {c: int((np.abs((df[c] - df[c].mean()) / df[c].std()) > 3).sum()) for c in numeric_cols})

# ======================================================================
# EDA2
# ======================================================================
# ---------- Data analysis 2: categorical features and correlations ----------
cat_cols = ["cp", "thal", "ca", "slope", "exang", "sex", "fbs", "restecg"]
fig, ax = plt.subplots(2, 4, figsize=(17, 7.5))
for a, col in zip(ax.flat, cat_cols):
    rate = df.groupby(col)["disease"].agg(["mean", "size"])
    a.bar(rate.index.astype(str), rate["mean"], color=BLUE)
    for i, (m, n) in enumerate(zip(rate["mean"], rate["size"])): a.text(i, m + 0.02, f"n={n}", ha="center", fontsize=8)
    a.axhline(df["disease"].mean(), color="black", ls="--", lw=1)
    a.set(title=f"Disease rate by {col}", ylim=(0, 1.12), ylabel="share with disease")
save(fig, "02_eda_categorical.png")

corr = df.corr()
fig, ax = plt.subplots(figsize=(9, 7.5))
im = ax.imshow(corr, cmap="coolwarm", vmin=-1, vmax=1); ax.grid(False)
ax.set_xticks(range(len(corr))); ax.set_xticklabels(corr.columns, rotation=60, ha="right")
ax.set_yticks(range(len(corr))); ax.set_yticklabels(corr.columns)
for i in range(len(corr)):
    for j in range(len(corr)): ax.text(j, i, f"{corr.iloc[i, j]:.1f}", ha="center", va="center", fontsize=7)
fig.colorbar(im, ax=ax, fraction=0.046); ax.set_title("Correlation matrix")
save(fig, "03_correlation_matrix.png")

print("Correlation with heart disease:")
print(corr["disease"].drop("disease").sort_values(key=abs, ascending=False).round(3).to_string())
print("\nStrongest feature-to-feature correlation:", corr.drop(columns="disease").drop(index="disease").abs().where(~np.eye(len(corr) - 1, dtype=bool)).max().max().round(2),
      "-> no severe multicollinearity (and trees do not mind it anyway)")

# ======================================================================
# SPLIT
# ======================================================================
# ---------- Step 1: features/target and train-test split ----------
X, y = df[feature_cols], df["disease"]
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, stratify=y, random_state=RS)
print(f"Train: {X_train.shape} (disease share {y_train.mean():.1%})   Test: {X_test.shape} (disease share {y_test.mean():.1%})")
print("\nNo scaling is needed: trees split on thresholds, so they are unaffected by feature units.")

# Shared tools used in all later steps
cv5 = StratifiedKFold(n_splits=5, shuffle=True, random_state=RS)
results = []                                     # one row per model, filled as we go

def evaluate(model, name):
    """Score a fitted classifier on the train and the (untouched) test set."""
    pred, proba = model.predict(X_test), model.predict_proba(X_test)[:, 1]
    row = {"Model": name, "Train Acc": accuracy_score(y_train, model.predict(X_train)),
           "Test Acc": accuracy_score(y_test, pred), "Precision": precision_score(y_test, pred),
           "Recall": recall_score(y_test, pred), "F1": f1_score(y_test, pred), "ROC-AUC": roc_auc_score(y_test, proba)}
    results.append(row)
    return row

# ======================================================================
# TREE_DEFAULT
# ======================================================================
# ---------- Step 2: Decision Tree with default settings (no depth limit) ----------
tree_full = DecisionTreeClassifier(random_state=RS).fit(X_train, y_train)
r = evaluate(tree_full, "Decision Tree (unrestricted)")
print(f"Depth = {tree_full.get_depth()}, leaves = {tree_full.get_n_leaves()}")
print(f"Train accuracy = {r['Train Acc']:.3f}   |   Test accuracy = {r['Test Acc']:.3f}   |   gap = {r['Train Acc'] - r['Test Acc']:.3f}")
print("\n-> The tree memorised the training set (100 %) but is much worse on new patients: classic OVERFITTING.")

# ======================================================================
# OVERFIT
# ======================================================================
# ---------- Step 3: Analyse overfitting and control tree depth ----------
# (a) vary max_depth; (b) cost-complexity pruning (ccp_alpha). Choice is based on CROSS-VALIDATION of the training set only.
cv_rep = RepeatedStratifiedKFold(n_splits=5, n_repeats=3, random_state=RS)

depth_rows = []
for d in range(1, 16):
    m = DecisionTreeClassifier(max_depth=d, random_state=RS)
    cvs = cross_val_score(m, X_train, y_train, cv=cv_rep)
    depth_rows.append({"max_depth": d, "train_acc": m.fit(X_train, y_train).score(X_train, y_train),
                       "cv_acc": cvs.mean(), "cv_std": cvs.std()})
depth_df = pd.DataFrame(depth_rows)
best_depth = int(depth_df.loc[depth_df["cv_acc"].idxmax(), "max_depth"])

path = DecisionTreeClassifier(random_state=RS).cost_complexity_pruning_path(X_train, y_train)
alphas = path.ccp_alphas[:-1]                                   # last alpha would prune the tree down to the root
alphas = alphas[::max(1, len(alphas) // 25)]
ccp_rows = []
for a in alphas:
    m = DecisionTreeClassifier(ccp_alpha=a, random_state=RS)
    ccp_rows.append({"ccp_alpha": a, "train_acc": m.fit(X_train, y_train).score(X_train, y_train),
                     "cv_acc": cross_val_score(m, X_train, y_train, cv=cv_rep).mean(), "leaves": m.get_n_leaves()})
ccp_df = pd.DataFrame(ccp_rows)

fig, ax = plt.subplots(1, 2, figsize=(15, 5))
ax[0].plot(depth_df.max_depth, depth_df.train_acc, "o-", color=RED, label="training accuracy")
ax[0].plot(depth_df.max_depth, depth_df.cv_acc, "o-", color=BLUE, label="cross-validation accuracy")
ax[0].fill_between(depth_df.max_depth, depth_df.cv_acc - depth_df.cv_std, depth_df.cv_acc + depth_df.cv_std, color=BLUE, alpha=0.15)
ax[0].axvline(best_depth, color=GREEN, ls="--", label=f"best CV depth = {best_depth}")
ax[0].set(title="Overfitting vs tree depth", xlabel="max_depth", ylabel="accuracy"); ax[0].legend()
ax[1].plot(ccp_df.ccp_alpha, ccp_df.train_acc, "o-", color=RED, label="training accuracy")
ax[1].plot(ccp_df.ccp_alpha, ccp_df.cv_acc, "o-", color=BLUE, label="cross-validation accuracy")
ax[1].set(title="Cost-complexity pruning (larger alpha = smaller tree)", xlabel="ccp_alpha", ylabel="accuracy"); ax[1].legend()
save(fig, "04_overfitting_depth_and_pruning.png")

print(depth_df.round(3).to_string(index=False))
print(f"\nDeeper trees keep improving training accuracy (-> 100 %) while CV accuracy peaks at depth {best_depth} and then falls or stalls: that is overfitting.")

# ======================================================================
# TREE_TUNED
# ======================================================================
# ---------- Step 4: Tune the tree (grid search with cross-validation on the training set) ----------
tree_grid = {"criterion": ["gini", "entropy"], "max_depth": [2, 3, 4, 5, 6, None],
             "min_samples_leaf": [1, 3, 5, 10], "ccp_alpha": [0, 0.01, 0.02]}
tree_search = GridSearchCV(DecisionTreeClassifier(random_state=RS), tree_grid, cv=cv_rep, scoring="accuracy", n_jobs=-1)
tree_search.fit(X_train, y_train)
tree_tuned = tree_search.best_estimator_
print("Best parameters:", tree_search.best_params_)
print(f"Best CV accuracy (train): {tree_search.best_score_:.3f}")
print(f"Tuned tree: depth = {tree_tuned.get_depth()}, leaves = {tree_tuned.get_n_leaves()}  (unrestricted tree had {tree_full.get_n_leaves()} leaves)")

r = evaluate(tree_tuned, "Decision Tree (tuned)")
print(f"\nTrain accuracy = {r['Train Acc']:.3f}   |   Test accuracy = {r['Test Acc']:.3f}   |   gap = {r['Train Acc'] - r['Test Acc']:.3f}")

# ======================================================================
# TREE_VIZ
# ======================================================================
# ---------- Step 5: Visualise the tree ----------
# (a) with matplotlib (always works)
fig, ax = plt.subplots(figsize=(20, 9))
plot_tree(tree_tuned, feature_names=feature_cols, class_names=CLASS_NAMES, filled=True, rounded=True, fontsize=9, ax=ax)
ax.set_title("Tuned decision tree (matplotlib)", fontsize=14)
save(fig, "05_tuned_tree_matplotlib.png")

# (b) with Graphviz (task requirement) – needs the Graphviz program installed on the computer
def render_graphviz(model, name, max_depth=None):
    dot = export_graphviz(model, out_file=None, feature_names=feature_cols, class_names=CLASS_NAMES,
                          filled=True, rounded=True, special_characters=True, max_depth=max_depth)
    (TREES / f"{name}.dot").write_text(dot)                       # the .dot source is always saved
    try:
        import graphviz
        graphviz.Source(dot).render(filename=name, directory=str(IMG), format="png", cleanup=True)
        print(f"Graphviz image saved: images/{name}.png")
        if "get_ipython" in globals():
            from IPython.display import Image, display
            display(Image(filename=str(IMG / f"{name}.png")))
    except Exception as e:
        print(f"(Graphviz program not found - PNG skipped, .dot file saved in results/trees/)  {type(e).__name__}")

render_graphviz(tree_tuned, "06_tuned_tree_graphviz")
render_graphviz(tree_full, "07_unrestricted_tree_graphviz_top3_levels", max_depth=3)   # the full tree is too big to read

print("\nHow to read a node:  feature <= threshold | gini/entropy (impurity) | samples | value = [no disease, disease] | class")
print("\nTop of the tuned tree as rules:")
from sklearn.tree import export_text
print(export_text(tree_tuned, feature_names=feature_cols, max_depth=3))

# ======================================================================
# RF_DEFAULT
# ======================================================================
# ---------- Step 6: Random Forest (default settings) and comparison with the single tree ----------
rf_default = RandomForestClassifier(n_estimators=100, oob_score=True, random_state=RS, n_jobs=-1).fit(X_train, y_train)
r = evaluate(rf_default, "Random Forest (default)")
print(f"Random Forest (100 trees): train acc = {r['Train Acc']:.3f} | test acc = {r['Test Acc']:.3f} | out-of-bag acc = {rf_default.oob_score_:.3f}")
print(f"Single unrestricted tree : test acc = {results[0]['Test Acc']:.3f}")
print("\nOut-of-bag (OOB) accuracy is a free validation estimate: each tree is scored on the ~37 % of rows it never saw.")

# ======================================================================
# RF_CURVE
# ======================================================================
# How many trees are enough? Track OOB accuracy while adding trees (warm_start keeps the old trees)
rf_w = RandomForestClassifier(warm_start=True, oob_score=True, random_state=RS, n_jobs=-1)
n_list, oob_acc = list(range(10, 301, 10)), []
for n in n_list:
    rf_w.set_params(n_estimators=n).fit(X_train, y_train)
    oob_acc.append(rf_w.oob_score_)

fig, ax = plt.subplots(figsize=(8.5, 4.8))
ax.plot(n_list, oob_acc, "o-", color=GREEN, label="Random Forest OOB accuracy")
ax.axhline(tree_search.best_score_, color=BLUE, ls="--", label=f"tuned single tree (CV accuracy {tree_search.best_score_:.3f})")
ax.set(title="More trees -> more stable accuracy (and no overfitting from adding trees)", xlabel="n_estimators", ylabel="accuracy"); ax.legend()
save(fig, "08_forest_size_curve.png")
print("OOB accuracy by forest size:", {n: round(oob_acc[n_list.index(n)], 3) for n in (10, 50, 100, 200, 300)})

# ======================================================================
# RF_TUNED
# ======================================================================
# ---------- Step 7: Tune the Random Forest ----------
rf_grid = {"n_estimators": [200], "max_depth": [3, 5, None], "min_samples_leaf": [1, 3], "max_features": ["sqrt", 0.5]}
rf_search = GridSearchCV(RandomForestClassifier(random_state=RS), rf_grid, cv=cv5, scoring="accuracy", n_jobs=-1)
rf_search.fit(X_train, y_train)
rf_tuned = rf_search.best_estimator_
print("Best parameters:", rf_search.best_params_)
print(f"Best CV accuracy (train): {rf_search.best_score_:.3f}")
r = evaluate(rf_tuned, "Random Forest (tuned)")
print(f"Train accuracy = {r['Train Acc']:.3f}   |   Test accuracy = {r['Test Acc']:.3f}")

# ======================================================================
# COMPARE
# ======================================================================
# ---------- Step 8: Compare all models on the untouched test set ----------
comparison = pd.DataFrame(results).set_index("Model")
print(comparison.round(3).to_string())

models = {"Decision Tree (unrestricted)": tree_full, "Decision Tree (tuned)": tree_tuned,
          "Random Forest (default)": rf_default, "Random Forest (tuned)": rf_tuned}
colors = [RED, ORANGE, BLUE, GREEN]

fig, ax = plt.subplots(1, 3, figsize=(18, 5))
for (name, m), c in zip(models.items(), colors):
    fpr, tpr, _ = roc_curve(y_test, m.predict_proba(X_test)[:, 1])
    ax[0].plot(fpr, tpr, color=c, lw=2, label=f"{name} (AUC {comparison.loc[name, 'ROC-AUC']:.3f})")
ax[0].plot([0, 1], [0, 1], "k--", lw=1); ax[0].legend(fontsize=8, loc="lower right")
ax[0].set(title="ROC curves (test set)", xlabel="False positive rate", ylabel="True positive rate")
comparison[["Test Acc", "Recall", "ROC-AUC"]].plot.bar(ax=ax[1], color=[BLUE, RED, GREEN], rot=20, width=0.8)
ax[1].set(title="Test performance", ylim=(0.5, 1.0)); ax[1].tick_params(axis="x", labelsize=8); ax[1].legend(fontsize=8)
w = 0.38; x = np.arange(len(comparison))
ax[2].bar(x - w/2, comparison["Train Acc"], w, color=ORANGE, label="train accuracy")
ax[2].bar(x + w/2, comparison["Test Acc"], w, color=BLUE, label="test accuracy")
ax[2].set_xticks(x); ax[2].set_xticklabels([n.replace(" (", "\n(") for n in comparison.index], fontsize=8)
ax[2].set(title="Overfitting check: train vs test accuracy", ylim=(0.5, 1.05)); ax[2].legend()
save(fig, "09_model_comparison.png")

fig, ax = plt.subplots(1, 4, figsize=(17, 4))
for a, (name, m) in zip(ax, models.items()):
    cm = confusion_matrix(y_test, m.predict(X_test))
    a.imshow(cm, cmap="Blues"); a.grid(False)
    for i in range(2):
        for j in range(2): a.text(j, i, cm[i, j], ha="center", va="center", fontsize=16, color="white" if cm[i, j] > cm.max() / 2 else "black")
    a.set_xticks([0, 1]); a.set_xticklabels(["No disease", "Disease"], fontsize=8); a.set_yticks([0, 1]); a.set_yticklabels(["No disease", "Disease"], fontsize=8)
    a.set_title(name, fontsize=9); a.set_xlabel("Predicted"); a.set_ylabel("Actual")
save(fig, "10_confusion_matrices.png")

# ======================================================================
# IMPORTANCE
# ======================================================================
# ---------- Step 9: Interpret feature importances ----------
# Three views: (1) single tree, (2) random forest impurity importance (both learned from the training data) and
# (3) permutation importance = how much the ROC-AUC DROPS on held-out patients when one feature is shuffled.
# Our test set has only 61 patients (too noisy), so (3) is averaged over 10 cross-validation folds covering all 302 patients.
perm_cv = RepeatedStratifiedKFold(n_splits=5, n_repeats=2, random_state=RS)
perm_folds = []
for tr_idx, va_idx in perm_cv.split(X, y):
    m = RandomForestClassifier(**rf_search.best_params_, random_state=RS, n_jobs=-1).fit(X.iloc[tr_idx], y.iloc[tr_idx])
    p = permutation_importance(m, X.iloc[va_idx], y.iloc[va_idx], n_repeats=10, random_state=RS, scoring="roc_auc")
    perm_folds.append(p.importances_mean)
perm_folds = np.array(perm_folds)

importance = pd.DataFrame({"tree_tuned": tree_tuned.feature_importances_,
                           "forest_impurity": rf_tuned.feature_importances_,
                           "forest_permutation (CV, AUC drop)": perm_folds.mean(axis=0)}, index=feature_cols)
perm_std = pd.Series(perm_folds.std(axis=0), index=feature_cols)

fig, ax = plt.subplots(1, 3, figsize=(17, 5.5))
for a, col, c in zip(ax, importance.columns, [BLUE, GREEN, PURPLE]):
    s = importance[col].sort_values()
    a.barh(s.index, s.values, color=c)
    if col.startswith("forest_perm"): a.errorbar(s.values, range(len(s)), xerr=perm_std[s.index].values, fmt="none", ecolor="black", lw=1)
    a.set(title=col.replace("_", " "), xlabel="importance")
save(fig, "11_feature_importance.png")

print(importance.sort_values("forest_impurity", ascending=False).round(3).to_string())
print("\nTop-5 features by each method:")
for col in importance.columns: print(f"  {col:36s}", list(importance[col].sort_values(ascending=False).head(5).index))

# ======================================================================
# CV
# ======================================================================
# ---------- Step 10: Cross-validation (the fair comparison) ----------
# A single 61-patient test set is noisy. So all four models are compared with REPEATED 5-fold CV on all 302 patients.
# The tuned models use NESTED CV: the grid search runs inside every training fold, so no information leaks from the validation fold.
outer = RepeatedStratifiedKFold(n_splits=5, n_repeats=2, random_state=RS)
cv_models = {
    "Decision Tree (unrestricted)": DecisionTreeClassifier(random_state=RS),
    "Decision Tree (tuned, nested)": GridSearchCV(DecisionTreeClassifier(random_state=RS), tree_grid, cv=cv5, n_jobs=-1),
    "Random Forest (default)": RandomForestClassifier(n_estimators=100, random_state=RS, n_jobs=-1),
    "Random Forest (tuned, nested)": GridSearchCV(RandomForestClassifier(random_state=RS), rf_grid,
                                                 cv=StratifiedKFold(3, shuffle=True, random_state=RS), n_jobs=-1)}
cv_scores, cv_rows = {}, []
for name, est in cv_models.items():
    out = cross_validate(est, X, y, cv=outer, scoring=["accuracy", "recall", "roc_auc"])
    cv_scores[name] = out["test_accuracy"]
    cv_rows.append({"Model": name, "CV Accuracy": out["test_accuracy"].mean(), "± std": out["test_accuracy"].std(),
                    "CV Recall": out["test_recall"].mean(), "CV ROC-AUC": out["test_roc_auc"].mean()})
cv_table = pd.DataFrame(cv_rows).set_index("Model")
print(cv_table.round(3).to_string())

fig, ax = plt.subplots(figsize=(10, 4.8))
ax.boxplot(list(cv_scores.values()), patch_artist=True, boxprops=dict(facecolor="#dbe6f4"), medianprops=dict(color=RED, lw=2))
ax.set_xticklabels([n.replace(" (", "\n(") for n in cv_scores])
ax.set(title="Accuracy over 10 cross-validation folds (5-fold x 2 repeats)", ylabel="accuracy"); ax.tick_params(axis="x", labelsize=8)
save(fig, "12_cross_validation_boxplot.png")

# ======================================================================
# REGRESSION
# ======================================================================
# ---------- Step 11 (extension): the same models for REGRESSION ----------
# The task says "classification & regression", so here is the regression version on the Task-3 housing data
# (same preprocessing and same split as Task 3, so the linear-regression baseline is directly comparable).
hd = pd.read_csv(HOUSING)
hd = hd[hd["median_house_value"] < 500001]                         # drop the capped target rows (as in Task 3)
h_tr, h_te = train_test_split(hd, test_size=0.2, random_state=RS)
med = h_tr["total_bedrooms"].median()
h_tr, h_te = h_tr.fillna({"total_bedrooms": med}), h_te.fillna({"total_bedrooms": med})
h_tr, h_te = pd.get_dummies(h_tr, columns=["ocean_proximity"], drop_first=True, dtype=int), pd.get_dummies(h_te, columns=["ocean_proximity"], drop_first=True, dtype=int)
h_te = h_te.reindex(columns=h_tr.columns, fill_value=0)
Xh_tr, yh_tr = h_tr.drop(columns="median_house_value"), h_tr["median_house_value"]
Xh_te, yh_te = h_te.drop(columns="median_house_value"), h_te["median_house_value"]

dt_reg_search = GridSearchCV(DecisionTreeRegressor(random_state=RS),
                             {"max_depth": [4, 6, 8, 10, 12, None], "min_samples_leaf": [1, 5, 20]}, cv=5, scoring="r2", n_jobs=-1).fit(Xh_tr, yh_tr)
reg_models = {"Linear Regression (Task 3)": LinearRegression(),
              "Decision Tree (unrestricted)": DecisionTreeRegressor(random_state=RS),
              f"Decision Tree (tuned {dt_reg_search.best_params_})": dt_reg_search.best_estimator_,
              "Random Forest (100 trees)": RandomForestRegressor(n_estimators=100, min_samples_leaf=3, max_features=0.5, random_state=RS, n_jobs=-1)}
reg_rows = []
for name, m in reg_models.items():
    if "tuned" not in name: m.fit(Xh_tr, yh_tr)
    p = m.predict(Xh_te)
    reg_rows.append({"Model": name, "Train R2": r2_score(yh_tr, m.predict(Xh_tr)), "Test R2": r2_score(yh_te, p),
                     "Test MAE ($)": mean_absolute_error(yh_te, p), "Test RMSE ($)": np.sqrt(mean_squared_error(yh_te, p))})
reg_table = pd.DataFrame(reg_rows).set_index("Model")
print(reg_table.round(3).to_string())

rf_reg = reg_models["Random Forest (100 trees)"]
pred_rf = rf_reg.predict(Xh_te)
fig, ax = plt.subplots(1, 3, figsize=(17, 5))
ax[0].barh([n.split(" (tuned")[0] + (" (tuned)" if "tuned" in n else "") for n in reg_table.index][::-1], reg_table["Test R2"][::-1], color=[GREEN, BLUE, ORANGE, RED])
ax[0].set(title="Test R² – regression", xlim=(0, 1)); ax[0].tick_params(axis="y", labelsize=8)
ax[1].scatter(yh_te, pred_rf, s=4, alpha=0.3, color=GREEN); ax[1].plot([0, 5e5], [0, 5e5], "r--")
ax[1].set(title=f"Random Forest: actual vs predicted (R² = {r2_score(yh_te, pred_rf):.2f})", xlabel="actual ($)", ylabel="predicted ($)")
fi = pd.Series(rf_reg.feature_importances_, index=Xh_tr.columns).sort_values().tail(8)
ax[2].barh(fi.index, fi.values, color=GREEN); ax[2].set(title="Random Forest regressor: top features")
save(fig, "13_regression_comparison.png")

# ======================================================================
# SAVE
# ======================================================================
# ---------- Save all results ----------
comparison.round(6).to_csv(RES / "model_comparison_test.csv")
cv_table.round(4).to_csv(RES / "cross_validation_summary.csv")
importance.round(5).sort_values("forest_impurity", ascending=False).to_csv(RES / "feature_importance.csv")
depth_df.round(4).to_csv(RES / "depth_sweep.csv", index=False)
reg_table.round(4).to_csv(RES / "regression_comparison.csv")
(RES / "best_params.json").write_text(json.dumps({"decision_tree": tree_search.best_params_, "random_forest": rf_search.best_params_}, indent=2, default=str))
pd.DataFrame({"actual": y_test, "tree_tuned": tree_tuned.predict(X_test), "forest_tuned": rf_tuned.predict(X_test)}, index=y_test.index).to_csv(RES / "test_predictions.csv")
print("Saved ->", sorted(p.name for p in RES.glob("*") if p.is_file()))
