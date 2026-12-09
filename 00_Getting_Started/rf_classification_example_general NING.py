# -*- coding: utf-8 -*-
"""
rf_classification_example.py
AI Starter Pack for landslide modelling - Example 0: your first AI classifier

Question:  will a slope fail? -> Landslide = 1 (yes) or 0 (no)

Inputs:
    Any number of numerical input variables.
    Input columns are identified automatically from the training CSV:
    every numerical column except OUTPUT_COLUMN is treated as an input.

Output:
    One binary classification variable, specified by OUTPUT_COLUMN.

Method:
    Random Forest classifier (scikit-learn)

How to run it in Spyder
  - Whole file at once: press F5 (or the green triangle "Run file").
  - Step by step: click inside a cell (a block that starts with "# %%")
    and press Shift+Enter. Spyder runs that cell and moves to the next one.
  Text results appear in the IPython Console, figures in the Plots pane,
  and the tables (data, X_train, new_sites...) in the Variable Explorer.

Files read (same folder as this script)
  landslide_sites.csv   training data: any number of numerical inputs + class
  new_sites.csv         new sites: same input columns, no class column required

Files written
  new_sites_predictions.csv
  fig1_confusion_matrix.png
  fig2_importance.png
  fig3_probability_map.png (when at least two inputs are available)
  ROC_curve_data.csv
  ROC_FIGURE.png
  rf_landslide_model.pkl  trained model, to reuse without retraining
"""

# %% 1. Libraries
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    classification_report,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import train_test_split


# %% 2. Settings: the only cell you need to change to use your own data
DATA_FILE = "landslide_sites.csv"
NEW_SITES_FILE = "new_sites.csv"

# Name of the binary output column (0 = no landslide, 1 = landslide).
OUTPUT_COLUMN = "Landslide"

TEST_FRACTION = 0.25    # Fraction of sites kept apart to test the model
N_TREES = 300           # Number of decision trees in the forest
RANDOM_SEED = 42        # Fixes random choices so results are repeatable

# Probability-map axes.
# Set both to the names of two input columns if you want to choose them.
# If left as None, the first two detected input columns are used.
# The other input variables are fixed at their median values.
MAP_X = None
MAP_Y = None


try:
    FOLDER = Path(__file__).resolve().parent
except NameError:       # __file__ does not exist in some console runs
    FOLDER = Path.cwd()


# %% 3. Read the data and identify the input variables automatically
data = pd.read_csv(FOLDER / DATA_FILE)

if OUTPUT_COLUMN not in data.columns:
    raise ValueError(
        f"Output column '{OUTPUT_COLUMN}' is not in {DATA_FILE}. "
        f"Columns found: {list(data.columns)}"
    )

# Identify all numerical columns except the specified output column.
# These columns become the model inputs, regardless of their number or names.
INPUT_COLUMNS = [
    column for column in data.select_dtypes(include=[np.number]).columns
    if column != OUTPUT_COLUMN
]

if not INPUT_COLUMNS:
    raise ValueError(
        "No numerical input columns were found. "
        "Check the CSV headings and data types."
    )

# Check that the output is numerical and contains exactly the classes 0 and 1.
if not pd.api.types.is_numeric_dtype(data[OUTPUT_COLUMN]):
    raise ValueError(
        f"Output column '{OUTPUT_COLUMN}' must be numerical and coded 0/1."
    )

classes = sorted(data[OUTPUT_COLUMN].dropna().unique().tolist())
if classes != [0, 1]:
    raise ValueError(
        f"Output column '{OUTPUT_COLUMN}' must contain both classes 0 and 1. "
        f"Classes found: {classes}"
    )

# Ensure all selected inputs are numerical and contain no missing/infinite data.
X = data[INPUT_COLUMNS].copy()
y = data[OUTPUT_COLUMN].copy()

if X.isna().any().any() or y.isna().any():
    raise ValueError(
        "Missing values were found in the input or output columns. "
        "Please correct the CSV before training."
    )

if not np.isfinite(X.to_numpy(dtype=float)).all():
    raise ValueError("Infinite values were found in the input columns.")

if not np.isfinite(y.to_numpy(dtype=float)).all():
    raise ValueError("Infinite values were found in the output column.")

y = y.astype(int)

print(f"Read {len(data)} sites from {DATA_FILE}")
print(f"Number of input variables: {len(INPUT_COLUMNS)}")
print("Input variables:")
for column in INPUT_COLUMNS:
    print(f"  {column}")

print(f"\nOutput variable: {OUTPUT_COLUMN}")
print(data.head())
print("\nSummary of the inputs:")
print(X.describe().round(2))
print("\nSites per class (0 = no landslide, 1 = landslide):")
print(y.value_counts().sort_index().to_string())


# %% 4. Split: training sites and test sites
# The model learns only from the training sites. The test sites are kept
# apart and used at the end, as if they were new, to check the model honestly.
# stratify=y keeps the same share of landslides in both groups.
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=TEST_FRACTION,
    random_state=RANDOM_SEED,
    stratify=y,
)
print(f"Training sites: {len(X_train)}   Test sites: {len(X_test)}")


# %% 5. Train the Random Forest
# Each tree learns from a random sample of the training sites. The sites a
# tree did not see are its "out-of-bag" (OOB) sites: a free first check.
model = RandomForestClassifier(
    n_estimators=N_TREES,
    oob_score=True,
    random_state=RANDOM_SEED,
    n_jobs=-1,
)
model.fit(X_train, y_train)
print(f"Out-of-bag accuracy: {model.oob_score_:.3f}")


# %% 6. Check the model on the test sites
y_pred = model.predict(X_test)                 # Predicted class, 0 or 1
p_test = model.predict_proba(X_test)[:, 1]     # Probability of class 1

accuracy = accuracy_score(y_test, y_pred)
baseline = max(y_test.mean(), 1 - y_test.mean())
test_auc = roc_auc_score(y_test, p_test)

print(f"Accuracy on test sites: {accuracy:.3f}")
print(f"  (always answering the most common class would give {baseline:.3f})")
print(f"ROC AUC on test sites:  {test_auc:.3f}   (0.5 = coin toss, 1.0 = perfect)")
print("\nDetails per class (precision: how many predicted landslides were real;"
      "\nrecall: how many real landslides were found):")
print(classification_report(
    y_test,
    y_pred,
    labels=[0, 1],
    target_names=["No landslide", "Landslide"],
    zero_division=0,
))

fig, ax = plt.subplots(figsize=(4.5, 4))
ConfusionMatrixDisplay.from_predictions(
    y_test,
    y_pred,
    display_labels=["No", "Yes"],
    cmap="Blues",
    colorbar=False,
    ax=ax,
)
ax.set_xlabel("Predicted landslide")
ax.set_ylabel("True landslide")
ax.set_title("Test sites: true vs predicted")
fig.tight_layout()
fig.savefig(FOLDER / "fig1_confusion_matrix.png", dpi=150)
plt.show()


# %% 6b. ROC CURVE: compute, plot and save
fpr, tpr, thresholds = roc_curve(y_test, p_test)

print("\nROC CURVE ANALYSIS")
print("------------------")
print(f"Area Under ROC Curve (AUC): {test_auc:.4f}")
print(f"Number of ROC points: {len(fpr)}")

# Save numerical ROC data
roc_data = pd.DataFrame({
    "False_Positive_Rate": fpr,
    "True_Positive_Rate": tpr,
    "Threshold": thresholds,
})
roc_data.to_csv(FOLDER / "ROC_curve_data.csv", index=False)

# Plot ROC curve
fig, ax = plt.subplots(figsize=(5, 5))
ax.plot(
    fpr,
    tpr,
    color="darkorange",
    lw=2,
    label=f"Random Forest (AUC = {test_auc:.3f})",
)
ax.plot(
    [0, 1],
    [0, 1],
    color="navy",
    lw=1.5,
    linestyle="--",
    label="Random classifier (AUC = 0.5)",
)
ax.set_xlim([0.0, 1.0])
ax.set_ylim([0.0, 1.05])
ax.set_xlabel("False Positive Rate")
ax.set_ylabel("True Positive Rate")
ax.set_title("Receiver Operating Characteristic (ROC)")
ax.legend(loc="lower right")
ax.grid(alpha=0.3)
fig.tight_layout()
fig.savefig(FOLDER / "ROC_FIGURE.png", dpi=300)
plt.show()

print("ROC figure saved: ROC_FIGURE.png")
print("ROC coordinates saved: ROC_curve_data.csv")


# %% 7. Which inputs matter? (permutation importance)
# Shuffle one input at a time on the test sites and see how much the score
# drops. A big drop means the model relies on that input.
perm = permutation_importance(
    model,
    X_test,
    y_test,
    scoring="roc_auc",
    n_repeats=20,
    random_state=RANDOM_SEED,
    n_jobs=-1,
)

importance = pd.DataFrame({
    "input": INPUT_COLUMNS,
    "drop_in_AUC": perm.importances_mean,
    "std": perm.importances_std,
}).sort_values("drop_in_AUC")

print(importance.round(3).to_string(index=False))

fig, ax = plt.subplots(figsize=(6, max(3, 0.35 * len(INPUT_COLUMNS))))
ax.barh(
    importance["input"],
    importance["drop_in_AUC"],
    xerr=importance["std"],
    color="tab:blue",
)
ax.set_xlabel("Drop in test AUC when the input is shuffled")
ax.set_title("Importance of each input")
fig.tight_layout()
fig.savefig(FOLDER / "fig2_importance.png", dpi=150)
plt.show()


# %% 8. Probability map for two inputs (if at least two are available)
# Probability of landslide over a grid of MAP_X and MAP_Y values,
# with every other input fixed at its median value.
# If MAP_X and MAP_Y are None, the first two detected inputs are used.
if len(INPUT_COLUMNS) >= 2:

    map_x = MAP_X if MAP_X is not None else INPUT_COLUMNS[0]
    map_y = MAP_Y if MAP_Y is not None else INPUT_COLUMNS[1]

    if map_x not in INPUT_COLUMNS or map_y not in INPUT_COLUMNS:
        raise ValueError(
            "MAP_X and MAP_Y must both be names of detected input columns."
        )

    if map_x == map_y:
        raise ValueError("MAP_X and MAP_Y must be two different inputs.")

    x_values = np.linspace(X[map_x].min(), X[map_x].max(), 120)
    y_values = np.linspace(X[map_y].min(), X[map_y].max(), 120)
    gx, gy = np.meshgrid(x_values, y_values)

    grid = pd.DataFrame(
        {column: np.full(gx.size, X[column].median())
         for column in INPUT_COLUMNS}
    )
    grid[map_x] = gx.ravel()
    grid[map_y] = gy.ravel()

    prob = model.predict_proba(grid[INPUT_COLUMNS])[:, 1].reshape(gx.shape)

    fixed = ", ".join(
        f"{column} = {X[column].median():.2f}"
        for column in INPUT_COLUMNS
        if column not in (map_x, map_y)
    )
    if not fixed:
        fixed = "no other inputs fixed"

    fig, ax = plt.subplots(figsize=(6, 4.5))
    filled = ax.contourf(
        gx,
        gy,
        prob,
        levels=np.linspace(0, 1, 11),
        cmap="RdYlGn_r",
    )
    ax.contour(gx, gy, prob, levels=[0.5], colors="black", linewidths=1.5)
    fig.colorbar(filled, ax=ax, label="Probability of landslide")
    ax.set_xlabel(map_x)
    ax.set_ylabel(map_y)
    ax.set_title(f"Black line: probability 0.5   ({fixed})", fontsize=9)
    fig.tight_layout()
    fig.savefig(FOLDER / "fig3_probability_map.png", dpi=150)
    plt.show()

else:
    print(
        "\nProbability map not generated: at least two input variables "
        "are required."
    )


# %% 9. Predict the new sites
new_sites = pd.read_csv(FOLDER / NEW_SITES_FILE)

# Check that every training input is present in the new-sites file.
missing_new = [column for column in INPUT_COLUMNS
               if column not in new_sites.columns]
if missing_new:
    raise ValueError(
        f"These input columns are missing from {NEW_SITES_FILE}: {missing_new}"
    )

# Use the same input columns and order as during training.
X_new = new_sites[INPUT_COLUMNS].copy()

if X_new.isna().any().any():
    raise ValueError(f"Missing input values found in {NEW_SITES_FILE}.")

if not np.isfinite(X_new.to_numpy(dtype=float)).all():
    raise ValueError(f"Infinite input values found in {NEW_SITES_FILE}.")

new_sites["P_landslide"] = model.predict_proba(X_new)[:, 1].round(3)
new_sites["Predicted_class"] = model.predict(X_new)

# A Random Forest cannot extrapolate: outside the range of the training data
# it just repeats combinations of values it has seen. Flag those sites.
outside = (X_new < X.min()) | (X_new > X.max())
new_sites["Outside_training_range"] = outside.any(axis=1)

print(new_sites.to_string(index=False))
new_sites.to_csv(FOLDER / "new_sites_predictions.csv", index=False)


# %% 10. Save the trained model
# To reuse it later without training again:
#     model = joblib.load("rf_landslide_model.pkl")
#     model.predict_proba(my_table[model.feature_names_in_])
#
# The model stores the training feature names in model.feature_names_in_.
joblib.dump(model, FOLDER / "rf_landslide_model.pkl")

print(
    "\nSaved: new_sites_predictions.csv, "
    "fig1_confusion_matrix.png, fig2_importance.png, "
    "fig3_probability_map.png (if at least two inputs), "
    "ROC_curve_data.csv, ROC_FIGURE.png, rf_landslide_model.pkl"
)
