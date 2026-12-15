# Development setup

Use Python 3.11 or 3.12 for the shared prototype unless the team verifies another version.

```bash
python -m venv .venv
# macOS/Linux
source .venv/bin/activate
# Windows PowerShell
# .venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

Run tests with `pytest`. Once the application entry point is implemented, run it with `streamlit run src/app/dashboard.py`.

Each teammate clones the same GitHub repository on their own laptop and works on a separate branch. Antigravity workspaces are local; GitHub is the shared synchronization point.
