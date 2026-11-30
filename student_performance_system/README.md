# AI-Based Student Performance Prediction System
Flask + SQLite + scikit-learn (Random Forest) + Bootstrap 5 + Chart.js.

## Setup
    python -m venv venv
    venv\Scripts\activate          # Windows   (Mac/Linux: source venv/bin/activate)
    pip install -r requirements.txt
    python train_model.py          # creates dataset/student_dataset.csv, models/model.pkl, models/metrics.json
    python app.py                  # open http://127.0.0.1:5000

Login: admin / admin123 (or register a new account). 15 sample students are loaded automatically.
Internet is needed in the browser for the Bootstrap/Chart.js CDN files.
