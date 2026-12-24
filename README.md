# Enterprise Support Intelligence Platform

![CI](https://github.com/<owner>/<repo>/actions/workflows/ci.yml/badge.svg)

An agentic RAG platform for enterprise IT support, ticket automation, and knowledge management.

## Tech Stack
- **Backend:** Python 3.12 + FastAPI
- **Frontend:** React + Vite
- **Database:** PostgreSQL 16 + pgvector + Full-Text Search
- **Orchestration:** LangGraph (single stateful graph)
- **ML:** scikit-learn (TF-IDF + Logistic Regression baseline, LinearSVC, RandomForest, XGBoost)
- **Evaluation & Tracking:** Ragas + MLflow

## Current Status
See [PROGRESS.md](./PROGRESS.md) for phase-by-phase progress. Currently in **Phase 1: Foundation**.

## Quick Start (Local PowerShell)
```powershell
cd "C:\Mega project 2"
Copy-Item .env.example .env
docker compose up -d postgres
```

Backend virtual environment:
```powershell
cd "C:\Mega project 2\backend"
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
uvicorn app.main:app --reload --port 8000
```

Frontend dev server:
```powershell
cd "C:\Mega project 2\frontend"
npm.cmd install
npm.cmd run dev
```
