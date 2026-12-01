"""
FastAPI Backend Application for Student Performance Prediction
Connects pre-trained pickle models with the Frontend UI.
Automatically detects and places column mode values whenever any input box is left empty.
"""

from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse, JSONResponse
from pydantic import BaseModel
from typing import Dict, Any, Optional
import os
import sys

from model_service import (
    model_service,
    UI_FIELDS,
    RAW_MODES,
    CLEAN_MODES,
    SAMPLE_STUDENTS,
    TARGET_MAPPINGS
)

app = FastAPI(
    title="Student Performance Prediction API",
    description="Multi-target ML prediction with automated column mode imputation for missing inputs.",
    version="1.0.0"
)

# Enable CORS for local and cross-origin frontend requests
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Mount static files directory
STATIC_DIR = os.path.join(os.path.dirname(__file__), "static")
if not os.path.exists(STATIC_DIR):
    os.makedirs(STATIC_DIR, exist_ok=True)

app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")

@app.get("/")
def serve_index():
    """Serves the frontend prediction UI."""
    index_path = os.path.join(STATIC_DIR, "index.html")
    if os.path.exists(index_path):
        return FileResponse(index_path)
    return JSONResponse({
        "message": "Student Performance Prediction API is running. UI file static/index.html will be served here."
    })

@app.get("/api/health")
def health_check():
    """Returns system status and model loading status."""
    return {
        "status": "healthy",
        "models_loaded": model_service.models_loaded,
        "python_version": sys.version,
        "total_fields": len(UI_FIELDS),
        "total_model_features": 45,
        "auto_mode_imputation_active": True
    }

@app.get("/api/modes")
def get_column_modes():
    """
    Returns column modes and field metadata for all fields.
    Used by the frontend to populate labels, placeholders, tooltips,
    and automatically place mode values when user leaves an input box.
    """
    return {
        "fields": UI_FIELDS,
        "raw_modes": RAW_MODES,
        "clean_modes": CLEAN_MODES,
        "total_fields": len(UI_FIELDS),
        "target_mappings": TARGET_MAPPINGS
    }

@app.get("/api/sample/{sample_type}")
def get_sample_student(sample_type: str):
    """
    Returns realistic sample student data ('high', 'medium', 'low', or 'mode').
    """
    sample_key = sample_type.lower()
    if sample_key in SAMPLE_STUDENTS:
        return {
            "status": "success",
            "sample_type": sample_key,
            "data": SAMPLE_STUDENTS[sample_key]
        }
    elif sample_key == "mode":
        return {
            "status": "success",
            "sample_type": "mode",
            "data": RAW_MODES
        }
    else:
        raise HTTPException(
            status_code=404,
            detail=f"Sample type '{sample_type}' not found. Available: high, medium, low, mode"
        )

@app.post("/api/predict")
async def predict_student_performance(request: Request):
    """
    Main prediction endpoint.
    Accepts student feature inputs as JSON.
    CRITICAL REQUIREMENT:
    If the user leaves ANY input box empty, null, or omitted,
    the API automatically places the column mode value from that column!
    """
    try:
        payload = await request.json()
        if not isinstance(payload, dict):
            payload = {}
    except Exception:
        payload = {}

    try:
        result = model_service.predict(payload)
        return {
            "status": "success",
            **result
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("app:app", host="127.0.0.1", port=8000, reload=True)
