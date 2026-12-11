"""Run the whole project with one command, on any computer (macOS, Linux, Windows, Nuvolos).

From the project folder, with the environment of requirements.txt activated:

    python main.py         short path: steps 5 to 7, from the tables included in data/ (about 25 minutes,
                           no internet access needed)
    python main.py full    full path: steps 1 to 7, downloads the data again from Hugging Face
                           (needs internet, a free Hugging Face account and "hf auth login")

Each notebook is run top to bottom in a fresh kernel (the Python of this environment) and saved with its
outputs. The run stops with an error message if a step fails.
"""

# Written with the help of Claude Code (Anthropic), at the author's request: a script that runs the
# steps in order on any operating system. The author reviewed it and ran it.

import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
CODE = ROOT / "code"


def run_notebook(name):
    """Execute code/<name>.ipynb from top to bottom in a fresh kernel and save it with its outputs."""
    import nbformat
    from nbclient import NotebookClient

    path = CODE / f"{name}.ipynb"
    nb = nbformat.read(path, as_version=4)
    # "python3" is the kernel of the Python running this script, so the installed packages are used;
    # the notebook runs from the code/ folder, as when it is opened in Jupyter
    NotebookClient(nb, timeout=None, kernel_name="python3", resources={"metadata": {"path": str(CODE)}}).execute()
    nbformat.write(nb, path)


def run_script(name, *args):
    """Run code/<name>.py from the project folder (the scripts write to data/)."""
    subprocess.run([sys.executable, str(CODE / f"{name}.py"), *args], cwd=ROOT, check=True)


def main():
    mode = sys.argv[1] if len(sys.argv) > 1 else "short"
    if mode not in ("short", "full"):
        sys.exit("Usage: python main.py [full]")

    steps = []
    if mode == "full":
        steps += [
            ("Step 1: download the market file", lambda: run_script("01_get_markets")),
            ("Step 2: filter the markets", lambda: run_notebook("02_explore")),
            ("Step 3: daily prices of the first market list", lambda: run_script("03_get_prices")),
            ("Step 3: daily prices of the final (v2) market list", lambda: run_script("03_get_prices", "v2")),
            ("Step 4: checks and J-7 modelling table", lambda: run_notebook("04_build_table")),
        ]
    steps += [
        ("Step 5: models at J-7", lambda: run_notebook("05_models")),
        ("Step 6: robustness checks and extensions", lambda: run_notebook("06_robustness_extensions")),
        ("Step 7: figures, tables and consistency checks", lambda: run_notebook("07_report_figures")),
    ]

    print(f"Python {sys.version.split()[0]} | project folder: {ROOT}")
    start_all = time.time()
    for label, step in steps:
        print(f"{label} ...", flush=True)
        start = time.time()
        step()
        print(f"   done in {(time.time() - start) / 60:.1f} min", flush=True)

    import pandas as pd
    checks = pd.read_csv(ROOT / "tables" / "consistency_checks.csv")
    passed = int(checks.iloc[:, -1].astype(str).eq("True").sum())
    print(f"Consistency checks passed: {passed} of {len(checks)} (see tables/consistency_checks.csv)")
    print(f"Done in {(time.time() - start_all) / 60:.0f} min. "
          "Results in results/, figures in figures/, tables in tables/.")
    if passed != len(checks):
        sys.exit("Some consistency checks failed: see tables/consistency_checks.csv")


if __name__ == "__main__":
    main()
