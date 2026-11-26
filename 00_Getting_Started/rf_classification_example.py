# -*- coding: utf-8 -*-
"""
rf_classification_example.py
AI Starter Pack for landslide modelling - Example 0: your first AI classifier

Question:  will a slope fail?            -> Landslide = 1 (yes) or 0 (no)
Inputs:    Slope_deg, Soil_depth_m, Rain_mm   (3 inputs)
Method:    Random Forest classifier (scikit-learn)

How to run it in Spyder
  - Whole file at once: press F5 (or the green triangle "Run file").
  - Step by step: click inside a cell (a block that starts with "# %%")
    and press Shift+Enter. Spyder runs that cell and moves to the next one.
  Text results appear in the IPython Console, figures in the Plots pane,
  and the tables (data, X_train, new_sites...) in the Variable Explorer.

Files read (same folder as this script)
  landslide_sites.csv   training data: 400 sites, 3 inputs + the class
  new_sites.csv         8 new sites, inputs only, to be predicted
Files written
  new_sites_predictions.csv
  fig1_confusion_matrix.png, fig2_importance.png, fig3_probability_map.png
  rf_landslide_model.pkl   the trained model, to reuse without retraining
"""

# %% 1. Libraries
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.metrics import (ConfusionMatrixDisplay, accuracy_score,
                             classification_report, roc_auc_score)
from sklearn.model_selection import train_test_split

# %% 2. Settings: the only cell you need to change to use your own data
DATA_FILE = "landslide_sites.csv"
NEW_SITES_FILE = "new_sites.csv"
INPUT_COLUMNS = ["Slope_deg", "Soil_depth_m", "Rain_mm"]
OUTPUT_COLUMN = "Landslide"          # must contain 0 (no) and 1 (yes)

TEST_FRACTION = 0.25    # 25 % of the sites are kept apart to test the model
N_TREES = 300           # number of decision trees in the forest
RANDOM_SEED = 42        # fixes the random choices, so results repeat exactly

MAP_X = "Slope_deg"     # the two inputs used for the probability map (figure 3)
MAP_Y = "Rain_mm"       # the other inputs are fixed at their median value

try:
    FOLDER = Path(__file__).resolve().parent
except NameError:       # __file__ does not exist in some console runs
    FOLDER = Path.cwd()

# %% 3. Read the data and look at it
data = pd.read_csv(FOLDER / DATA_FILE)

missing = [c for c in INPUT_COLUMNS + [OUTPUT_COLUMN] if c not in data.columns]
if missing:
    raise ValueError(f"Columns {missing} are not in {DATA_FILE}. "
                     f"Columns found: {list(data.columns)}")

print(f"Read {len(data)} sites from {DATA_FILE}")
print(data.head())
print("\nSummary of the inputs:")
print(data[INPUT_COLUMNS].describe().round(2))
print("\nSites per class (0 = no landslide, 1 = landslide):")
print(data[OUTPUT_COLUMN].value_counts().sort_index().to_string())

X = data[INPUT_COLUMNS]      # inputs
y = data[OUTPUT_COLUMN]      # output (the class)

# %% 4. Split: training sites and test sites
# The model learns only from the training sites. The test sites are kept
# apart and used at the end, as if they were new, to check the model honestly.
# stratify=y keeps the same share of landslides in both groups.
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=TEST_FRACTION, random_state=RANDOM_SEED, stratify=y)
print(f"Training sites: {len(X_train)}   Test sites: {len(X_test)}")

# %% 5. Train the Random Forest
# Each tree learns from a random sample of the training sites. The sites a
# tree did not see are its "out-of-bag" (OOB) sites: a free first check.
model = RandomForestClassifier(n_estimators=N_TREES, oob_score=True,
                               random_state=RANDOM_SEED, n_jobs=-1)
model.fit(X_train, y_train)
print(f"Out-of-bag accuracy: {model.oob_score_:.3f}")

# %% 6. Check the model on the test sites
y_pred = model.predict(X_test)                 # predicted class, 0 or 1
p_test = model.predict_proba(X_test)[:, 1]     # predicted probability of class 1

accuracy = accuracy_score(y_test, y_pred)
baseline = max(y_test.mean(), 1 - y_test.mean())
auc = roc_auc_score(y_test, p_test)
print(f"Accuracy on test sites: {accuracy:.3f}")
print(f"  (always answering the most common class would give {baseline:.3f})")
print(f"ROC AUC on test sites:  {auc:.3f}   (0.5 = coin toss, 1.0 = perfect)")
print("\nDetails per class (precision: how many predicted landslides were real;"
      "\nrecall: how many real landslides were found):")
print(classification_report(y_test, y_pred,
                            target_names=["No landslide", "Landslide"]))

fig, ax = plt.subplots(figsize=(4.5, 4))
ConfusionMatrixDisplay.from_predictions(
    y_test, y_pred, display_labels=["No", "Yes"], cmap="Blues",
    colorbar=False, ax=ax)
ax.set_xlabel("Predicted landslide")
ax.set_ylabel("True landslide")
ax.set_title("Test sites: true vs predicted")
fig.tight_layout()
fig.savefig(FOLDER / "fig1_confusion_matrix.png", dpi=150)
plt.show()

# %% 7. Which inputs matter? (permutation importance)
# Shuffle one input at a time on the test sites and see how much the score
# drops. A big drop means the model relies on that input.
perm = permutation_importance(model, X_test, y_test, scoring="roc_auc",
                              n_repeats=20, random_state=RANDOM_SEED)
importance = pd.DataFrame({
    "input": INPUT_COLUMNS,
    "drop_in_AUC": perm.importances_mean,
    "std": perm.importances_std,
}).sort_values("drop_in_AUC")
print(importance.round(3).to_string(index=False))

fig, ax = plt.subplots(figsize=(5, 3))
ax.barh(importance["input"], importance["drop_in_AUC"],
        xerr=importance["std"], color="tab:blue")
ax.set_xlabel("Drop in test AUC when the input is shuffled")
ax.set_title("Importance of each input")
fig.tight_layout()
fig.savefig(FOLDER / "fig2_importance.png", dpi=150)
plt.show()

# %% 8. Probability map for two inputs
# Probability of landslide over a grid of MAP_X and MAP_Y values,
# with every other input fixed at its median.
x_values = np.linspace(X[MAP_X].min(), X[MAP_X].max(), 120)
y_values = np.linspace(X[MAP_Y].min(), X[MAP_Y].max(), 120)
gx, gy = np.meshgrid(x_values, y_values)
grid = pd.DataFrame({c: np.full(gx.size, X[c].median()) for c in INPUT_COLUMNS})
grid[MAP_X] = gx.ravel()
grid[MAP_Y] = gy.ravel()
prob = model.predict_proba(grid[INPUT_COLUMNS])[:, 1].reshape(gx.shape)

fixed = ", ".join(f"{c} = {X[c].median():.2f}"
                  for c in INPUT_COLUMNS if c not in (MAP_X, MAP_Y))
fig, ax = plt.subplots(figsize=(6, 4.5))
filled = ax.contourf(gx, gy, prob, levels=np.linspace(0, 1, 11), cmap="RdYlGn_r")
ax.contour(gx, gy, prob, levels=[0.5], colors="black", linewidths=1.5)
fig.colorbar(filled, ax=ax, label="Probability of landslide")
ax.set_xlabel(MAP_X)
ax.set_ylabel(MAP_Y)
ax.set_title(f"Black line: probability 0.5   ({fixed})", fontsize=9)
fig.tight_layout()
fig.savefig(FOLDER / "fig3_probability_map.png", dpi=150)
plt.show()

# %% 9. Predict the new sites
new_sites = pd.read_csv(FOLDER / NEW_SITES_FILE)
X_new = new_sites[INPUT_COLUMNS]
new_sites["P_landslide"] = model.predict_proba(X_new)[:, 1].round(2)
new_sites["Predicted_class"] = model.predict(X_new)

# A Random Forest cannot extrapolate: outside the range of the training data
# it just repeats the nearest values it has seen. Flag those sites.
outside = (X_new < X.min()) | (X_new > X.max())
new_sites["Outside_training_range"] = outside.any(axis=1)

print(new_sites.to_string(index=False))
new_sites.to_csv(FOLDER / "new_sites_predictions.csv", index=False)

# %% 10. Save the trained model
# To reuse it later without training again:
#     model = joblib.load("rf_landslide_model.pkl")
#     model.predict_proba(my_table[INPUT_COLUMNS])
joblib.dump(model, FOLDER / "rf_landslide_model.pkl")
print("\nSaved: new_sites_predictions.csv, fig1-fig3 (.png), rf_landslide_model.pkl")
