Setup Guide — ANSYS MAPDL Single and Multi Element Test (Epithelial)

Overview
--------
This guide shows how to create a Python virtual environment (venv), install project dependencies, and run basic tests and example scripts for this repository.

Prerequisites
-------------
- Python 3.10+ installed and available on PATH
- Git installed and configured
- (Optional) ANSYS MAPDL if you intend to run MAPDL-specific tooling

Create a virtual environment (venv)
----------------------------------
Windows (PowerShell):

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

Windows (CMD):

```cmd
python -m venv .venv
.\.venv\Scripts\activate.bat
```

macOS / Linux:

```bash
python3 -m venv .venv
source .venv/bin/activate
```

Install requirements
--------------------
With the virtual environment active, run:

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

Conda alternative
------------------
If you prefer conda:

```bash
conda create -n mapdl_env python=3.10
conda activate mapdl_env
pip install -r requirements.txt
```

What the requirements contain
----------------------------
The `requirements.txt` file includes common scientific and dev packages used across the project (numerics, plotting, YAML parsing, testing). If you need additional domain-specific packages (e.g., PyMAPDL or ANSYS SDKs) install them separately.

Running tests and example scripts
---------------------------------
- Run the test suite (uses `pytest`):

```bash
pytest -q
```

- Run an example script (from repo root):

```bash
python run_batch.py
```

Notes and troubleshooting
-------------------------
- If imports fail, confirm the virtual environment is activated and that `pip install -r requirements.txt` finished successfully.
- For Windows PowerShell, execution policy may block scripts; run PowerShell as admin and set:

```powershell
Set-ExecutionPolicy -ExecutionPolicy RemoteSigned -Scope CurrentUser
```

Contributing
------------
- Create a new branch for changes: `git checkout -b feat/your-change`
- Run tests locally and open a PR against `master`.

Further help
------------
If you want, I can add per-script examples in `docs/` or a minimal demo notebook. Tell me which examples you'd like documented.
