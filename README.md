# Can Machine Learning Beat Polymarket Prices?

This project tests whether machine learning models using market characteristics measured
7 days before resolution (J-7) predict the outcome of binary Polymarket markets better than
the market price itself. On 17,916 test markets, the models improve the Brier score only
slightly (committee of models: -0.0007 overall, -0.0017 for prices between 0.05 and 0.95,
95% bootstrap intervals over events): the price is already close to calibrated.

Paper: `paper.pdf`. Recording: `recording.mp4` (or the link given here).

## Quick start (for the evaluator)

Open a terminal (macOS, Linux, Windows or a Nuvolos terminal) and run:

| | macOS, Linux, Nuvolos | Windows |
|---|---|---|
| 0. Get the project | `git clone https://github.com/tamarachvr/polymarket-ml---Tamara-Chevre.git` then `cd polymarket-ml---Tamara-Chevre` | same |
| 1. Create the environment | `python3 -m venv .venv` | `py -m venv .venv` |
| 2. Activate it | `source .venv/bin/activate` | `.venv\Scripts\activate` |
| 3. Install the packages | `pip install -r requirements.txt` | `pip install -r requirements.txt` |
| 4. Run the whole project | `python main.py` | `python main.py` |

Python 3.12 or 3.13 is needed (`python3 --version` shows it).

`python main.py` runs the notebooks 05, 06 and 07 from top to bottom, each in a fresh kernel,
and saves them with their outputs (about 25 minutes on a recent laptop, 45 minutes on
Nuvolos; no internet access and no account needed: the input tables are in `data/`). It prints each step and its running time, and
ends with `Consistency checks passed: 39 of 39` and `Done in ... min. Results in results/,
figures in figures/, tables in tables/.` If a step fails, it stops with an error message. On Nuvolos, Jupyter prints the line
`WARNING | Kernel is running over TCP without encryption` at each step: it is harmless.
The notebooks, results, figures and tables are also saved in the repository, so they can be
read without running anything.

## Installation

Python 3.12 or 3.13 (tested with 3.13.17 on macOS and 3.12.12 on Nuvolos); the package
versions are fixed in `requirements.txt`.
The commands are those of the quick start above. The notebooks use the standard kernel
"Python 3" (`python3`): once the environment is activated, `jupyter lab` (or VS Code with
the `.venv` interpreter selected) opens them with the installed packages.

On a Mac, create the environment outside folders synced by iCloud (such as Desktop or
Documents): iCloud can remove files from it, which breaks the installed packages.

## How to run

All commands are run from the project folder, with the environment activated. Each notebook
runs top to bottom in a fresh kernel. `python main.py` runs the short path, and
`python main.py full` runs the full path. Each step can also be run on its own: open the
notebook in Jupyter and choose "Run All", or run the script with `python`.

**Short path (about 25 minutes).** The tables built by steps 1 to 4 are included in `data/`.
Run only the modelling steps:

| Step | File | What it does | Time |
|---|---|---|---|
| 5 | `code/05_models.ipynb` | Fits and evaluates the models at J-7 | 6 min |
| 6 | `code/06_robustness_extensions.ipynb` | Other horizons (J-3, J-14, J-30), leakage checks and extensions | 18 min |
| 7 | `code/07_report_figures.ipynb` | Figures and tables of the paper, consistency checks | 1 min |

**Full path (about 45 minutes, plus the download).** Rebuilds everything from the source
data. Steps 1 and 3 need internet access; step 3 needs a free Hugging Face account and
`hf auth login` (Hugging Face limits anonymous requests; no key is stored in the code).

| Step | Command or file | What it does | Time |
|---|---|---|---|
| 1 | `python code/01_get_markets.py` | Downloads the market file (546 MB) | a few minutes |
| 2 | `code/02_explore.ipynb` | Filters the markets, writes the two market lists | 1 min |
| 3 | `python code/03_get_prices.py`, then `python code/03_get_prices.py v2` | Reads the remote trades file and writes one row per market and day, for each list | about 9 min each |
| 4 | `code/04_build_table.ipynb` | Checks the daily prices, cleans the markets, builds the J-7 table | 2 min |
| 5 to 7 | as above | | 25 min |

Times were measured on a MacBook Pro (Apple silicon, 8 cores). On Nuvolos (1 compute unit)
the short path took 45 minutes (step 5: 8 min, step 6: 37 min, step 7: under 1 min). Random seeds are fixed (42), so the
results are the same at each run, up to rounding in the last decimals.

## Checks against information leakage

Every feature is computed only from daily rows dated on or before the reference date
(7 days before the scheduled end date at J-7). This is checked in the code, not only stated:
`utils.check_no_lookahead` replaces every daily row dated after the reference date by random
values and computes all the features again; they must be identical, otherwise the notebook
stops with an error. It runs in `04_build_table.ipynb` (section 5.6, with a control showing
that a feature using later prices is detected) and in `06_robustness_extensions.ipynb`
(section 1, at J-3, J-7, J-14 and J-30). The train/test split is by time and by event, and
all settings are chosen by cross-validation on the training set only.

## What it produces

- `data/model_table.parquet`: one row per market (89,576 markets, 24,370 events) with the
  features at J-7, the outcome and the time-based train/test split (step 4).
- `data/model_table_j3.parquet`, `_j14`, `_j30`: the same table at other horizons (step 6).
- `results/`: Brier scores with bootstrap intervals (`brier_test.csv`,
  `brier_robustness.csv`, `robustness_*.csv`), test predictions (`*.parquet`), decision-tree
  leaves and Gaussian-mixture groups (`tree_leaves.csv`, `gmm_*.csv`) (steps 5 and 6).
- `figures/`: the figures of the paper, in PDF and PNG (fig01 to fig08; figure 6 has two
  parts, 06a and 06b) (step 7).
- `tables/`: the tables of the paper, in LaTeX and CSV, and `consistency_checks.csv`
  (39 checks between the steps, all must be True) (step 7).

## Data

- Source: `SII-WANGZJ/Polymarket_data` on Hugging Face
  (https://huggingface.co/datasets/SII-WANGZJ/Polymarket_data), files `markets.parquet`
  and `quant.parquet`. Licence: MIT, as stated on the dataset card. Downloaded on
  23 October 2026; the trades run until 4 October 2026.
- Polymarket's own API is blocked in Switzerland, so this public copy is used.
- `data/markets.parquet` is not in the repository (546 MB, above GitHub's 100 MB limit):
  step 1 downloads it. `quant.parquet` (about 45 GB) is read remotely by step 3 and never
  downloaded.

Files in `data/`:

| File | Made by | Content |
|---|---|---|
| `markets_filtered.csv` | step 2 | First market list: 109,665 resolved Yes/No markets (used by the checks V1 to V6 of step 4) |
| `markets_filtered_v2.csv` | steps 2 and 4 | Final market list: 146,276 markets |
| `daily_prices.parquet` | step 3 | Daily prices and activity of the first list (used by the checks V1 to V6 of step 4) |
| `daily_prices_v2.parquet` | step 3 (`v2`) | Daily prices and activity of the final list (2.4 million rows) |
| `model_table*.parquet` | steps 4 and 6 | Modelling tables (see above) |

Step 3 converts the trade timestamps to calendar days in Zurich time (set in
`code/03_get_prices.py`), so that a new run gives the same days on any computer.

The cleaning steps and the number of markets removed at each step are shown in
`02_explore.ipynb` and `04_build_table.ipynb`, and described in the paper.

## Resources

Beyond the Nuvolos workspace, step 3 was run on a MacBook Pro: it reads a 45 GB remote
file (about 9 minutes per run, with a 4 GB memory limit set in the script). Its outputs are
included in `data/`, so the short path does not need it.

## Repository structure

    README.md, requirements.txt, main.py (runs every step), paper.pdf
    code/      steps 01 to 07 (one stage per file) and utils.py (functions shared by the notebooks:
               cleaning, features, leakage check, models and their settings, bootstrap)
    data/      input and intermediate tables
    results/   model results
    figures/   figures of the paper
    tables/    tables of the paper

## Use of AI tools

The code was written with the help of Claude Code and Claude (Anthropic), at the author's
request; each file states at its top what the tool was asked to produce. The author chose
the question, the data and the methods, reviewed the code and ran it. The full declaration
is in the appendix of the paper.
