# 🎓 Student Performance Prediction Web Application

An end-to-end Machine Learning web application with a modern frontend UI and FastAPI backend connected to 4 pre-trained scikit-learn models (`.pkl`).

---

## ⚡ Core Feature: Automated Column Mode Imputation
> **"If user leaves any input box empty, then automatically place the mode value from that column."**

This is enforced across both the frontend and backend:
1. **Frontend Real-Time Placement (`blur` & `change` events)**:
   - When a user enters any input box and leaves it without typing or clears it, the UI **instantly populates that field with its exact column mode**.
   - Displays a micro-animation with feedback: `⚡ Auto-placed Mode: [value]`.
   - Each input field has an interactive `Mode: [val]` badge that can be clicked to quickly set that column's mode.
2. **Frontend Form Submission**:
   - Right before submitting, any empty box is automatically filled with its column mode.
3. **Backend API Safety Layer (`/api/predict`)**:
   - Even if external API requests send missing fields, nulls, or empty strings, the backend validates every field and automatically substitutes that column's mode before feeding the 45-feature tensor into the scikit-learn models.
   - The response includes an `imputed_fields` array showing exactly which fields were auto-filled with modes.

---

## 🤖 Connected Pre-Trained Models

The API connects to all 4 pre-trained pickle files:
1. `linear_exam_score.pkl`: Linear Regression model predicting continuous **Exam Score** (0–100%).
2. `logistic_pass_status.pkl`: Logistic Regression model predicting **Pass Status** (Pass / Fail) with confidence probabilities.
3. `logistic_performance_grade.pkl`: Logistic Regression model predicting **Letter Grade** (A, B, C, D, F) with full class probabilities.
4. `logistic_performance_level.pkl`: Logistic Regression model predicting **Performance Level** (High, Medium, Low).

---

## 📁 Project Structure

```
Student_PErformanceee/
├── app.py                             # FastAPI server & endpoints
├── model_service.py                   # Model loader, auto-imputation & feature engineering
├── linear_exam_score.pkl              # Pretrained Linear Regression
├── logistic_pass_status.pkl           # Pretrained Logistic Regression (Pass/Fail)
├── logistic_performance_grade.pkl     # Pretrained Logistic Regression (Grades A-F)
├── logistic_performance_level.pkl     # Pretrained Logistic Regression (High/Med/Low)
├── cleaned_student_exam_performance.csv
├── student_exam_performance.csv
├── student_performance_preprocessing.ipynb
├── requirements.txt
├── run_app.bat                        # Windows 1-click launcher
└── static/
    ├── index.html                     # Responsive UI frontend
    ├── style.css                      # Modern glassmorphism dark theme
    └── script.js                      # UI logic, auto-mode blur handler & API calls
```

---

## 🚀 How to Run

### Option 1: Double-click Windows Launcher
Double-click `run_app.bat` — it automatically starts the server and opens `http://127.0.0.1:8000` in your browser.

### Option 2: From Terminal
```powershell
py -3.14 -m uvicorn app:app --host 127.0.0.1 --port 8000 --reload
```
Then visit:
```
http://127.0.0.1:8000
```

---

## 📡 API Endpoints

- `GET /` — Serves the interactive Web UI.
- `GET /api/modes` — Returns all column modes, ranges, options, and descriptions.
- `GET /api/health` — Returns status of models and server.
- `GET /api/sample/{high|medium|low|mode}` — Loads realistic student profiles.
- `POST /api/predict` — Main prediction endpoint. Auto-imputes any missing or empty fields with column modes, runs all 4 models, and returns predictions with confidence scores.
