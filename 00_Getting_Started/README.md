# Getting started

Four steps, about 30 minutes, Windows. No programming experience needed.

## 1. Install Python

1. Download **`Miniforge3-Windows-x86_64.exe`** from <https://github.com/conda-forge/miniforge>.
2. Run it. Choose **Just Me** and keep all default options.
3. From the Start menu, open **Miniforge Prompt**.

## 2. Install Spyder

In the Miniforge Prompt, type this and press Enter. Answer `y` when asked.

```
conda create -n aipack -c conda-forge python=3.12 spyder scikit-learn pandas matplotlib joblib
```

Then open Spyder:

```
conda activate aipack
spyder
```

Use these two lines every time you want to open Spyder.

## 3. Download the code

1. Open the GitHub page of the course: <https://github.com/wangning9871/landslide-ai-starter-pack>. No account or login is needed.
2. Click the green **Code** button, then **Download ZIP**.
3. Right-click the ZIP file, choose **Extract All**.

## 4. Run the example

1. In Spyder: **File → Open** → `00_Getting_Started\rf_classification_example.py`.
2. Press **F5**.
3. Text results appear in the **Console**, figures in the **Plots** pane.

To go step by step, click inside a block starting with `# %%` and press **Shift+Enter**.

---

## The example

**Question:** will a slope fail?

| Input | Output |
|---|---|
| Slope angle, soil depth, 24 h rainfall | Landslide: 1 = yes, 0 = no |

A Random Forest learns from 400 sites, is tested on sites it has not seen, and then predicts 8 new sites (`new_sites.csv`).

To use your own data, change only cell 2 of the code (file name and column names).

## Problems

- **`No module named 'sklearn'`**: open Spyder from the Miniforge Prompt as in step 2.
- **`'conda' is not recognized`**: use **Miniforge Prompt**, not the normal Command Prompt.
- **`FileNotFoundError`**: keep the CSV files in the same folder as the code.
