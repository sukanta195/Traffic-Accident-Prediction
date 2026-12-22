# Traffic Accident Prediction System

A full-stack educational web application built with **React + Vite** (frontend) and **Python Flask + scikit-learn** (backend) that predicts whether an accident is **Likely** or **Unlikely** based on 12 driving, road, weather, and vehicle inputs.

> **Educational Data Notice:** The dataset (`backend/data/traffic_accident_dataset.csv`) is **synthetically generated** for academic/learning purposes. Predictions must **not** be treated as validated real-world accident risk assessments.

## Project Structure

```text
Traffic-Accident-Prediction/
|-- .gitignore
|-- README.md
|-- backend/
|   |-- .python-version
|   |-- Procfile
|   |-- app.py
|   |-- generate_dataset.py
|   |-- requirements.txt
|   |-- train_model.py
|   |-- data/
|   |   |-- traffic_accident_dataset.csv
|   |-- models/
|       |-- model.pkl
|       |-- features.pkl
|-- frontend/
    |-- .env.example
    |-- index.html
    |-- package.json
    |-- vercel.json
    |-- vite.config.js
    |-- public/
    |-- src/
        |-- App.css
        |-- App.jsx
        |-- main.jsx
```

## Run Locally (Windows PowerShell)

Open **two** PowerShell terminals:

### 1. Start the Flask Backend
```powershell
cd Traffic-Accident-Prediction\backend
.\.venv\Scripts\Activate.ps1
python app.py
```
Backend runs at `http://127.0.0.1:5000` (endpoints: `/`, `/health`, `POST /predict`).

### 2. Start the React Frontend
```powershell
cd Traffic-Accident-Prediction\frontend
npm run dev
```
Open the URL printed by Vite (usually `http://localhost:5173`).  
When `VITE_API_URL` is not set, the frontend automatically connects to `http://127.0.0.1:5000`.

---

## Deploy Online (GitHub + Render + Vercel)

### Step 1: Upload to GitHub
Upload the contents of the **`Traffic-Accident-Prediction/`** folder as the root of a new GitHub repository (so `backend/` and `frontend/` are directly inside the repo root).

Make sure `.gitignore` is in place so `.venv/`, `node_modules/`, `dist/`, `__pycache__/`, and `.env` files are **never** uploaded. Keep `backend/models/model.pkl` and `backend/models/features.pkl` **included** so Render can load the trained model.

```powershell
cd Traffic-Accident-Prediction
git init
git add .
git commit -m "Initial commit - deployment ready"
git branch -M main
git remote add origin https://github.com/<your-username>/<your-repo-name>.git
git push -u origin main
```

### Step 2: Deploy the Backend on Render
1. Log in to [Render](https://render.com) and click **New → Web Service**.
2. Connect your GitHub repository.
3. Configure these settings:
   - **Root Directory:** `backend`
   - **Runtime:** `Python 3`
   - **Build Command:** `pip install -r requirements.txt`
   - **Start Command:** `gunicorn app:app --bind 0.0.0.0:$PORT --workers 1 --timeout 120`
   - **Instance Type:** `Free` (for college demos)
4. Add Environment Variables:
   - `PYTHON_VERSION` = `3.10.10`
   - `ALLOWED_ORIGINS` = `http://localhost:5173` *(you will update this to your Vercel URL after Step 3!)*
5. Click **Create Web Service** and wait for deployment to finish.
6. Copy your Render URL (example: `https://traffic-accident-api.onrender.com`) and test `https://<your-render-url>/health` in your browser. You should see `"model_loaded": true`.

### Step 3: Deploy the Frontend on Vercel
1. Log in to [Vercel](https://vercel.com) and click **Add New → Project**.
2. Import the same GitHub repository.
3. Configure these settings:
   - **Framework Preset:** `Vite`
   - **Root Directory:** `frontend`
   - **Build Command:** `npm run build`
   - **Output Directory:** `dist`
4. Add Environment Variable:
   - `VITE_API_URL` = `https://<your-render-url>.onrender.com` *(no trailing slash)*
5. Click **Deploy** and copy your live Vercel URL (example: `https://traffic-accident-prediction.vercel.app`).

### Step 4: Lock Down CORS on Render
1. Go back to your Render backend service → **Environment**.
2. Update `ALLOWED_ORIGINS` to your exact Vercel URL:
   ```text
   https://<your-vercel-app>.vercel.app
   ```
   *(If you need multiple origins, separate them with commas, no spaces needed.)*
3. Save changes and let Render redeploy automatically.

### Step 5: Test the Public Website
1. Open your Vercel URL on desktop or mobile.
2. Submit the form and verify that **Accident Likely** or **Accident Unlikely** and a percentage probability appear.
3. Note: On Render's free tier, the backend sleeps after ~15 minutes of inactivity. The first request after sleep can take **30–60 seconds** to wake up.
