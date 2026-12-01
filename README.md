[README.md](https://github.com/user-attachments/files/35694051/README.md)
# AI Starter Pack for Landslide Modelling

**Getting started:** install Spyder, download the example and run your first AI model.

About 30 minutes · Windows 10 or 11 · No programming experience needed

| Part | What | Time |
|---|---|---|
| 1 | [Install Spyder and the AI packages](#part-1-install-spyder-and-the-ai-packages) | 20 min |
| 2 | [Download the example from GitHub](#part-2-download-the-example-from-github) | 5 min |
| 3 | [Run the first example](#part-3-run-the-first-example) | 5 min |

You do this only once. Afterwards, you only need Part 3: open Spyder and run a code.

The same guide as a Word file: [Getting_Started_Guide.docx](Getting_Started_Guide.docx) (click it, then the download button).

---

## Part 1. Install Spyder and the AI packages

**Spyder** is the program where you open and run the codes. The codes also need some **packages** (ready-made tools for AI, tables and figures). A free installer called **Miniforge** installs Python; then one command installs Spyder and all the packages together.

### Step 1. Download Miniforge

> **Note:** Miniforge is **not** Spyder. It is the installer that you use in Step 4 to get Spyder.

1. Click this link: <https://github.com/conda-forge/miniforge/releases/latest/download/Miniforge3-Windows-x86_64.exe>
2. The download starts at once (about 160 MB). No account or login is needed.
3. When it finishes, the file **Miniforge3-Windows-x86_64.exe** is in your **Downloads** folder.

### Step 2. Install Miniforge

1. Open your **Downloads** folder and double-click **Miniforge3-Windows-x86_64.exe**.
2. Click **Next**, then **I Agree**.
3. Choose **Just Me (recommended)** and click **Next**.
4. Keep the proposed folder and click **Next**. Do not change it: Spyder looks for Miniforge there.
5. Keep the default options and click **Install**. When it finishes, click **Next** and **Finish**.

### Step 3. Open the Miniforge Prompt

1. Click the Windows **Start** button and type **miniforge**.
2. Click **miniforge3 Prompt** (on some computers it is called **Miniforge Prompt**).
3. A black window opens. This is where you type the commands of Steps 4 and 5.

![The miniforge3 Prompt](images/step3_prompt.png)

*The miniforge3 Prompt. You type after the `>` sign.*

> **If the search finds nothing:** open the Start menu, click **All apps**, scroll to the folder **miniforge3** and click **miniforge3 Prompt** inside it.

### Step 4. Install Spyder and the packages

1. Copy the line below, paste it into the black window (right-click pastes) and press **Enter**:

   ```
   conda create -n aipack -c conda-forge python=3.12 spyder scikit-learn pandas matplotlib joblib
   ```

2. The window lists what it will install and asks `Proceed ([y]/n)?`. Type **y** and press **Enter**.
3. Wait 5 to 10 minutes. It is finished when the window shows `done` and the lines below, and waits again after a new `>`.

![The end of a successful installation](images/step4_done.png)

*The end of a successful installation.*

This makes a separate workspace called **aipack** with Python 3.12, Spyder and these packages:

| Package | What it does in the course |
|---|---|
| scikit-learn | The AI models (for example, Random Forest) |
| pandas | Reads and writes tables (CSV files) |
| matplotlib | Draws the figures |
| joblib | Saves a trained model to a file |

> **Do this only once.** If you run the command again, the window asks `Remove existing environment?`. Type **n**: the workspace already exists.

### Step 5. Open Spyder

In the same black window, type these two lines, pressing **Enter** after each one:

```
conda activate aipack
spyder
```

Spyder opens after a few seconds. Check the bar at the bottom of the Spyder window: it must say **Conda: aipack (Python 3.12…)**. If it does, the installation is complete.

![The bottom bar of Spyder](images/step5_statusbar.png)

*The bottom bar of Spyder when everything is installed correctly.*

> **Next time:** open Spyder with the icon **Spyder 6 (aipack)** on your desktop or in the Start menu (folder **miniforge3 spyder**). You do not need the black window any more.

---

## Part 2. Download the example from GitHub

**GitHub** is a website where the course files are kept, like a shared folder on the internet. **You do not need an account and you do not need to log in to download the files.**

### Step 6. Download all the files

1. You are already on the course page: <https://github.com/wangning9871/landslide-ai-starter-pack>
2. Above the list of files, on the right, click the green button **<> Code**.
3. A small menu opens. At the bottom of it, click **Download ZIP**.
4. A ZIP file with all the course files is saved in your **Downloads** folder.

> **Tip:** If your browser translates the page into another language, the buttons and file names change. Choose **Show original** in the translation bar.

### Step 7. Unzip the files

1. Open your **Downloads** folder.
2. Right-click the ZIP file and choose **Extract All…**
3. Click **Browse**, choose a place you can find easily (for example **Documents**) and click **Extract**.

Inside the extracted folder there is a folder **00_Getting_Started** with these files:

| File | What it is |
|---|---|
| `rf_classification_example.py` | The first example: the code you will run |
| `landslide_sites.csv` | Training data: 400 slopes, 3 inputs and the answer (landslide or not) |
| `new_sites.csv` | 8 new slopes, inputs only, for the model to predict |
| `make_landslide_data.py` | Shows how the data were made. You do not need to run it |

> **Important:** Always work with the extracted folder, not with the ZIP file, and keep the CSV files in the same folder as the code.

---

## Part 3. Run the first example

### Step 8. Open the example in Spyder

1. Open Spyder (Step 5) and check that the bottom bar says **Conda: aipack**.
2. Click **File → Open**.
3. Go to the extracted folder, open **00_Getting_Started** and choose **rf_classification_example.py**.

### Step 9. Run it

Press **F5** (or click the green triangle ▶ in the toolbar). If a window asks how to run the file, click **Run**. The run takes about half a minute. While it runs, the small square at the top right of the Console is red.

![Spyder after running the first example](images/step9_spyder.png)

*Spyder after running the first example.*

1. **Run file** (or press **F5**): runs the whole code.
2. **Console**: the text results appear here.
3. **Plots** tab: click it to see the three figures. Next to it, **Variable Explorer** shows the tables (double-click a name to open it).
4. **Conda: aipack**: shows that Spyder uses the right installation.

> **Tip:** To learn step by step, click inside a block that starts with `# %%` and press **Shift+Enter**. Spyder runs only that block and moves to the next one.

### Step 10. Check your results

Everyone gets the same numbers, so you can check that everything works. Scroll up in the Console to find this part:

![The main results in the Console](images/step10_results.png)

| In the Console | Expected value |
|---|---|
| Sites per class | 0: 222, 1: 178 |
| Training sites / Test sites | 300 / 100 |
| Out-of-bag accuracy | 0.900 |
| Accuracy on test sites | 0.900 (always answering the most common class would give 0.550) |
| ROC AUC on test sites | 0.963 |
| Most important input | Slope_deg, then Soil_depth_m, then Rain_mm |
| New sites predicted as landslide | S4 and S5. S8 is marked as outside the training range |

The run also writes these files in the **00_Getting_Started** folder:

- `fig1_confusion_matrix.png`, `fig2_importance.png`, `fig3_probability_map.png`: the three figures.
- `new_sites_predictions.csv`: the predictions for the 8 new sites. It opens in Excel.
- `rf_landslide_model.pkl`: the trained model, saved to be used again without training.

### What the example does

The example asks: **will a slope fail?** A Random Forest (300 decision trees) learns from 400 slopes described by slope angle, soil depth and 24-hour rainfall. It is then tested on 100 slopes it has not seen, and finally predicts 8 new slopes. To use your own data, change only block 2 of the code (file name and column names).

---

## If something goes wrong

### You see CondaError or NameError in Spyder

![CondaError and NameError in Spyder](images/problem_commands_in_spyder.png)

The commands `conda activate aipack` and `spyder` were typed inside Spyder. Type them in the black **miniforge3 Prompt** window instead (Step 3).

### You see No module named 'joblib' (or 'sklearn')

![No module named joblib](images/problem_no_module.png)

Spyder is not using the aipack installation (the bottom bar does not say **Conda: aipack**). Close **every** Spyder window, then open **Spyder 6 (aipack)** (Step 5).

### You see a red box: Spyder couldn't find Conda

![Spyder couldn't find Conda](images/problem_no_conda.png)

This happens if Miniforge was installed in another folder. In Spyder:

1. Click **Tools → Preferences → Python interpreter**.
2. In **Conda executable**, choose the file `Scripts\conda.exe` inside the Miniforge folder. Click **OK**.
3. Close the Console tab and open a new one (**Consoles → New console**).

### Other problems

| What you see | What to do |
|---|---|
| The search does not find **Miniforge Prompt** | It is called **miniforge3 Prompt**. Look in **Start → All apps → miniforge3** (Step 3). |
| `'conda' is not recognized` | You are in the normal Command Prompt. Use the **miniforge3 Prompt** (Step 3). |
| `FileNotFoundError` | The CSV files are not next to the code, or you are running from inside the ZIP. Use the extracted folder (Step 7). |
| The figures do not appear | Click the **Plots** tab, or **Window → Panes → Plots**. |
| The installer is blocked | Your antivirus or IT department may block new programs. Ask them to allow Miniforge. |
