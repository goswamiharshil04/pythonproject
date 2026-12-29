# AgriSuggest (reconstructed runnable demo)

A small runnable reconstruction based on the code and report excerpts supplied in chat. The original backend excerpt omitted its embedded frontend, and the supplied HTML was entity-escaped, so this repository contains a separated, valid frontend and a compact FastAPI backend rather than a byte-for-byte copy. `docs/AgriSuggest_IEEE_Research_Paper.pdf` and `docs/AgriSuggest_Phase_1_Submission.pdf` are text-only replacements based on the extracted document text, not the original PDF files; figures and original page layout are not reproduced.

## Run

```bash
python -m venv .venv
. .venv/bin/activate  # Windows: .venv\\Scripts\\activate
pip install -r requirements.txt
python agrisuggest_app.py
```

Open <http://127.0.0.1:8000>; API docs are at `/docs`. The app uses a local SQLite file (`agrisuggest.db`) for saved predictions. Endpoints include `/api/predict`, `/api/predict/presets`, `/api/predict/simulate-climate`, `/api/crops`, `/api/history`, and CSV export at `/api/history/export`.

**Important:** this reconstructed prototype uses centroid-distance scoring, not trained Random Forest/XGBoost artifacts. Reported paper accuracy figures are not measured by this reconstruction; treat all outputs as demonstration guidance and validate decisions with local agronomists.
