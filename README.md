# Crypto Storytelling Dashboard

A small Flask web app that reads local CSV data (produced by your data collection scripts) and shows interactive Plotly charts plus short "story" text blocks.

Files created:
- `app.py` - Flask application
- `templates/` - Jinja2 templates (`base.html`, `index.html`)
- `static/style.css` - small styling
- `requirements.txt` - Python dependencies

How to run:

1. Ensure you have your data CSVs in `data/top_coins.csv` and `data/historical_data.csv`. If not, run your existing `fetch_data.py` to create them.

2. Create and activate a virtual environment (optional but recommended):

```bash
python -m venv .venv
.\.venv\Scripts\activate
```

3. Install dependencies:

```bash
pip install -r requirements.txt
```

4. Run the app:

```bash
python app.py
```

5. Open http://127.0.0.1:5000 in your browser.

Notes:
- The app expects the CSV structure that your scripts already produce. If column names differ, adjust `app.py` accordingly.
- This is intentionally minimal. I can add more storytelling sections, export endpoints, or a deployment-ready Dockerfile if you want.
