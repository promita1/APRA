import os
from pathlib import Path
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from dotenv import load_dotenv

from .models.schemas import AnalyzeRequest, AnalyzeResponse
from .services.pipeline import run_pipeline

load_dotenv()

app = FastAPI(title="APRA Demo", version="1.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"] ,
    allow_headers=["*"],
)

BASE_DIR = Path(__file__).resolve().parents[1]  # repo root (apra-demo/)
STATIC_BASE_URL = os.environ.get("STATIC_BASE_URL", "http://localhost:8000/static")

# Serve /static/... -> repo files (data/figures etc.)
app.mount("/static", StaticFiles(directory=str(BASE_DIR), html=False), name="static")

@app.get("/health")
def health():
    return {
        "ok": True,
        "model": os.environ.get("OPENAI_MODEL", "gpt-4o-mini")
    }

@app.post("/analyze", response_model=AnalyzeResponse)
def analyze(req: AnalyzeRequest):
    result = run_pipeline(
        topic=req.topic,
        max_papers=req.max_papers,
        max_figures_per_paper=req.max_figures_per_paper,
        base_dir=str(BASE_DIR),
        static_base_url=STATIC_BASE_URL
    )
    return result
