# Can Machine Learning Beat Polymarket Prices?

This project tests whether machine learning models using market characteristics measured 7 days before resolution (T-7) predict the outcome of binary Polymarket markets better than the market price itself. On 17,916 test markets, the models improve the Brier score only slightly (committee of models: -0.0007 overall, -0.0017 for prices between 0.05 and 0.95, 95% bootstrap intervals over events): the price is already close to calibrated.

The paper is `paper.pdf`. The video presentation (about 12 minutes) is on YouTube: https://youtu.be/Nyer3ps9Y0Q

## Quick start

Python 3.12 or 3.13 is needed (`python3 --version` shows it). Open a terminal and run the commands below, one block after the other. They are the same on macOS, Linux, Nuvolos and Windows, except in step 2.

**1. Get the project** (all systems):

```
git clone https://github.com/tamarachvr/polymarket-ml---Tamara-Chevre.git
cd polymarket-ml---Tamara-Chevre
```

**2. Create and activate the environment.** On macOS, Linux and Nuvolos:

```
python3 -m venv .venv
source .venv/bin/activate
```

On Windows:

```
py -m venv .venv
.venv\Scripts\activate
```

**3. Install the packages** (all systems):

```
pip install -r requirements.txt
```

**4. Run the project** (all systems):

```
python main.py
```

`python main.py` runs the notebooks 05, 06 and 07 from top to bottom, each in a fresh kernel, and saves them with their outputs. It takes about 25 minutes on a recent laptop and 45 minutes on Nuvolos, with no internet access or account needed. It prints each step and its running time, and ends with `Consistency checks passed: 39 of 39`. If a step fails, it stops with an error message. On Nuvolos, the line `WARNING | Kernel is running over TCP without encryption` is printed at each step: it is harmless.

To run the notebooks one by one instead of `python main.py`, do steps 1 to 3 first (the packages of `requirements.txt` are needed in both cases), then open `code/05_models.ipynb`, `code/06_robustness_extensions.ipynb` and `code/07_report_figures.ipynb` in this order and run each from top to bottom.

The notebooks, results, figures and tables are also saved in the repository, so they can be read without running anything. To open a notebook yourself, run `jupyter lab` with the environment activated (or select the `.venv` interpreter in VS Code).

## Steps

The code is split into seven steps, one stage per file in `code/`. Steps 1 to 4 download the data and build the modelling table. Their outputs are saved in `data/`, so the data used in the paper stays fixed and `python main.py` only runs the modelling steps:

| Step | File | What it does | Time |
|---|---|---|---|
| 5 | `code/05_models.ipynb` | Fits and evaluates the models at T-7 | 6 min |
| 6 | `code/06_robustness_extensions.ipynb` | Other horizons (T-3, T-14, T-30), leakage checks and extensions | 18 min |
| 7 | `code/07_report_figures.ipynb` | Figures and tables of the paper, consistency checks | 1 min |

The earlier steps are kept to show how the data were obtained:

| Step | File | What it does | Time |
|---|---|---|---|
| 1 | `code/01_get_markets.py` | Downloads the market file (546 MB) | a few minutes |
| 2 | `code/02_explore.ipynb` | Filters the markets, writes the two market lists | 1 min |
| 3 | `code/03_get_prices.py` (run once, then with `v2`) | Reads the remote trades file and writes one row per market and day | about 9 min each |
| 4 | `code/04_build_table.ipynb` | Checks the daily prices, cleans the markets, builds the T-7 table | 2 min |

`python main.py full` runs all seven steps (about 45 minutes plus the download). It needs internet access, a free Hugging Face account and `hf auth login`, because Hugging Face limits anonymous requests (no key is stored in the code).

Times were measured on a MacBook Pro (Apple silicon, 8 cores); on Nuvolos (1 compute unit), steps 5 to 7 took 45 minutes. Random seeds are fixed, so the results are the same at each run, up to rounding in the last decimals.

## Resources

Steps 5 to 7 run on Nuvolos. Step 3 was run on a MacBook Pro: it reads a 45 GB remote file, with a 4 GB memory limit set in the script. Its outputs are included in `data/`.

## Checks against information leakage

Every feature is computed only from daily rows dated on or before the reference date (7 days before the scheduled end date at T-7). This is checked in the code: `utils.check_no_lookahead` replaces every daily row dated after the reference date by random values and computes all the features again. They must be identical, otherwise the notebook stops with an error. It runs in `04_build_table.ipynb` (section 5.6, with a control showing that a feature using later prices is detected) and in `06_robustness_extensions.ipynb` (section 1, at T-3, T-7, T-14 and T-30). The train/test split is by time and by event, and all settings are chosen by cross-validation on the training set only.

## Outputs

- `data/model_table.parquet`: one row per market (89,576 markets, 24,370 events) with the features at T-7, the outcome and the train/test split. `model_table_j3`, `_j14` and `_j30` are the same table at other horizons.
- `results/`: Brier scores with bootstrap intervals, test predictions, decision-tree leaves and Gaussian-mixture groups.
- `figures/`: the figures of the paper, in PDF and PNG (fig01 to fig08; figure 6 has two parts, 06a and 06b).
- `tables/`: the tables of the paper, in LaTeX and CSV, and `consistency_checks.csv` (39 checks between the steps, all must be True).

## Data

- Source: `SII-WANGZJ/Polymarket_data` on Hugging Face (https://huggingface.co/datasets/SII-WANGZJ/Polymarket_data), files `markets.parquet` and `quant.parquet`. Licence: MIT, as stated on the dataset card. Polymarket's own API is blocked in Switzerland, so this public copy is used.
- The data were downloaded on 23 October 2026. At that date, the most recent data in the dataset were from 4 October 2026 ("data through 2026-10-04" on the dataset page), so markets scheduled to end after 4 October 2026 are removed (step 2). The period studied, mostly 2025 and 2026, is what remains after the filters; it was not chosen.
- `data/markets.parquet` is not in the repository (546 MB, above GitHub's 100 MB limit): step 1 downloads it. `quant.parquet` (about 45 GB) is read remotely by step 3 and never downloaded.

Files in `data/`:

| File | Made by | Content |
|---|---|---|
| `markets_filtered.csv` | step 2 | First market list: 109,665 resolved Yes/No markets (used by the checks V1 to V6 of step 4) |
| `markets_filtered_v2.csv` | steps 2 and 4 | Final market list: 146,276 markets |
| `daily_prices.parquet` | step 3 | Daily prices and activity of the first list (used by the checks V1 to V6 of step 4) |
| `daily_prices_v2.parquet` | step 3 (`v2`) | Daily prices and activity of the final list (2.4 million rows) |
| `model_table*.parquet` | steps 4 and 6 | Modelling tables (see above) |

Step 3 converts the trade timestamps to calendar days in Zurich time, so that a new run gives the same days on any computer. The cleaning steps and the number of markets removed at each step are shown in `02_explore.ipynb` and `04_build_table.ipynb`, and described in the paper.

## Repository structure

    README.md, requirements.txt, main.py (runs every step), paper.pdf
    code/      steps 01 to 07 and utils.py (functions shared by the notebooks)
    data/      input and intermediate tables
    results/   model results
    figures/   figures of the paper
    tables/    tables of the paper

## Use of AI tools

The research question, the choice of data, the methods, the cleaning rules and the adjustments made along the way are the author's. Claude Code and Claude (Anthropic) were used as coding assistants: the author set out what each part should do, Claude helped write and debug the code and discuss the reasoning, and the author reviewed the code, ran it and checked the results. Claude also helped find the data source. Help received, file by file:

| File | Help from Claude |
|---|---|
| `code/01_get_markets.py` | None: written by the author (Claude helped find the data source) |
| `code/02_explore.ipynb` | Code to load and filter the markets and write the two market lists |
| `code/03_get_prices.py` | Code to aggregate the remote trades file into one row per market and day (DuckDB) |
| `code/04_build_table.ipynb` | Code to check the daily prices, clean the markets, build the T-7 table and the leakage check |
| `code/05_models.ipynb` | Code to fit, tune and evaluate the models (Brier score, bootstrap, calibration, tree, GMM) |
| `code/06_robustness_extensions.ipynb` | Code for the T-3, T-14 and T-30 tables, the robustness checks and the extensions |
| `code/07_report_figures.ipynb` | Code for the figures and tables of the paper and the consistency checks |
| `code/utils.py` | The functions shared by the notebooks |
| `main.py` | The script that runs all the steps in order |

The full declaration is in the appendix of the paper.
