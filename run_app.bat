@echo off
cd /d "%~dp0"
if not exist "models\best_model.joblib" (
  echo Training model artifacts are missing. Run: python -m src.train_model
  pause
  exit /b 1
)
python -m streamlit run website\app.py
