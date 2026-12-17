# Deployment & Reproducibility Guide

## 1. Local Execution

1. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```
2. **Run the complete statistical & ML pipeline (regenerates tables, Excel/LaTeX, figures, logs):**
   ```bash
   python run_pipeline.py
   ```
3. **Run automated QA tests:**
   ```bash
   python -m pytest tests/ -v
   ```
4. **Launch the 9-page Streamlit Research Dashboard locally:**
   ```bash
   streamlit run app.py
   ```

---

## 2. GitHub Preparation

Ensure the repository contains:
- `app.py` (Streamlit entry point at repository root)
- `requirements.txt` (all Python dependencies)
- `.streamlit/config.toml` (medical theme & server config)
- `config/`, `src/`, `data/`, `models/`, `outputs/`, `reports/`, `assets/`, `notebooks/`, `tests/`
- Relative paths only (handled via `pathlib.Path(__file__).resolve().parent` in `config/settings.py`)

Verify `.gitignore` excludes `__pycache__/`, `.pytest_cache/`, `*.pyc`, and `.ipynb_checkpoints/` before pushing:
```bash
git init
git add .
git commit -m "Upgrade Diabetes Risk Prediction to research-grade platform"
git branch -M main
git remote add origin https://github.com/<your-username>/Diabetes_Risk_Prediction.git
git push -u origin main
```

---

## 3. Deploying to Streamlit Community Cloud (Primary Target)

1. Sign in to [share.streamlit.io](https://share.streamlit.io) with your GitHub account.
2. Click **New app** and select your `Diabetes_Risk_Prediction` repository (`main` branch).
3. Set **Main file path** to `app.py`.
4. Click **Deploy**. Streamlit Community Cloud will automatically install `requirements.txt`, apply `.streamlit/config.toml`, and host the 9-page dashboard using relative paths and `@st.cache_data` / `@st.cache_resource` caching.

> **Note on `data/dataset.csv` size:** `data/dataset.csv` is ~13 MB, well within GitHub's 100 MB file limit and Streamlit Community Cloud's memory limits.

---

## 4. Note on Vercel Architecture

Vercel is a serverless frontend/API platform optimized for Node.js/Next.js and lightweight Python serverless functions; it does **not** natively host persistent WebSocket-based Python **Streamlit** servers (`streamlit run app.py`).

If a Vercel frontend is desired in the future, the recommended decoupled architecture is:
1. **Frontend (Vercel):** Next.js / React static or SSR UI calling a REST prediction endpoint.
2. **Backend (Render / Railway / Fly.io / Streamlit Community Cloud):** FastAPI microservice or Streamlit app serving the `joblib` models and precomputed `outputs/` artifacts.
