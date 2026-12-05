# Setting up the project on your own computer

This guide sets up everything you need to run the tests and the notebooks locally.
Every command is run from a terminal opened in the project folder (`Nepali-Tokenization-Tax/`).

If you only want to run the notebooks in Google Colab, you can skip this file: Colab already
has Python and installs what each notebook needs.

---

## 1. Check that Python is installed

```bash
python3 --version
```

You need Python 3.10 or newer. This project was set up and tested with **Python 3.14.4** on Linux.

> On Linux, the command is usually `python3`, not `python`. Inside the virtual environment
> (step 2) both names work.

## 2. Create a virtual environment

A **virtual environment** is a private folder of Python packages just for this project.
It keeps this project's package versions separate from other projects and from your system,
so installing something here cannot break anything else.

```bash
python3 -m venv .venv
```

This creates a folder called `.venv/`. You only do this once. It should not be uploaded to
GitHub (it is large and specific to your computer), so it is listed in `.gitignore`.

> If you get an error saying `ensurepip is not available`, install the venv package first:
> `sudo apt install python3-venv` (Ubuntu/Debian), then run the command again.

## 3. Turn the virtual environment on

```bash
source .venv/bin/activate          # Linux / macOS
.venv\Scripts\activate             # Windows (Command Prompt or PowerShell)
```

Your prompt now starts with `(.venv)`. Do this **every time** you open a new terminal for this
project. To turn it off again, type `deactivate`.

## 4. Install the packages

```bash
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

`requirements.txt` lists the exact package versions this project was tested with, so you get the
same results as the author.

If `requirements.txt` is not there yet, install the main packages directly:

```bash
python -m pip install tokenizers numpy pandas matplotlib pytest datasets jupyter nbconvert ipykernel
```

| Package | What it is used for |
|---|---|
| `tokenizers` | Hugging Face library that trains the byte-level BPE tokenizers |
| `numpy`, `pandas` | Random sampling, tables and CSV files |
| `matplotlib` | Draws the charts |
| `datasets` | Downloads Wikipedia text from Hugging Face |
| `pytest` | Runs the unit tests in `tests/` |
| `jupyter`, `nbconvert`, `ipykernel` | Open and run the notebooks |

## 5. Run the unit tests

```bash
python -m pytest tests -q
```

The tests use small made-up sentences, so they need no internet and finish in a few seconds.
You should see something like `12 passed`. If a test fails, the code in `mono_tokenizer.py`
does not behave as expected, so fix that before trusting any experiment results.

## 6. Open the notebooks

```bash
jupyter notebook
```

This opens a browser tab. Click a notebook (for example `experiment2_monolingual.ipynb`) to open
it. In VS Code you can instead open the `.ipynb` file and choose `.venv` as the kernel
(top-right corner, "Select Kernel").

Experiment 2 has a `QUICK_TEST` switch near the top:

- `QUICK_TEST = True`: a small, fast run to check that everything works end to end.
- `QUICK_TEST = False`: the full experiment. It takes much longer and needs a stable internet
  connection, because it downloads FLORES-200 and Wikipedia text.

---

## Common problems

| Problem | Fix |
|---|---|
| `python: command not found` | Use `python3`, or activate the virtual environment first (step 3). |
| `ModuleNotFoundError: No module named 'tokenizers'` | The virtual environment is not active, or step 4 was skipped. |
| The notebook cannot find a package that is installed | The notebook is using a different Python. Select the `.venv` kernel. |
| Downloads fail in the notebook | Check your internet connection. FLORES-200 and Wikipedia are downloaded the first time. |
