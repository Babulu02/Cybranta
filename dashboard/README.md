# PHANTOMGRID Cascaded Open-Set Triage Dashboard

Static, offline-capable project dashboard (HTML, CSS, vanilla JS, inline SVG charts — no external CDNs).

## Rebuild Dashboard Data

From the project root:

```powershell
.\.venv\Scripts\python.exe scripts/build_dashboard_data.py
.\.venv\Scripts\python.exe scripts/verify_dashboard_qa.py
```

## Preview Locally

Inside `dashboard/`:

```powershell
cd dashboard
python -m http.server 8000
```

Then open `http://localhost:8000` in your browser.
