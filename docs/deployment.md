# Deployment Guide

This guide covers running **Enterprise Support Intelligence Platform** locally with Docker Compose and deploying it to low-cost / free-tier cloud hosting.

---

## 1. Local Docker Compose (Recommended)

### Prerequisites
- Docker Desktop (with WSL2 enabled on Windows)
- A `.env` file in the repository root copied from `.env.example`

> **Windows Note:** Always wrap paths containing spaces in double quotes (for example, `cd "C:\Mega project 2"`). Inside `docker-compose.yml`, all volume mounts use relative paths (`./data`, `./experiments`, `./backend/ml_artifacts`, `./mlflow`) so spaces in parent folder names do not break mounts.

### Start the Full Stack

From the project root (`"C:\Mega project 2"`):

**PowerShell:**
```powershell
Copy-Item .env.example .env -ErrorAction SilentlyContinue
docker compose up --build
```

**CMD:**
```cmd
if not exist .env copy .env.example .env
docker compose up --build
```

What starts:
1. **`postgres`** (`pgvector/pgvector:pg16`): PostgreSQL 16 with the `vector` extension and named volume `postgres_data`.
2. **`backend`** (FastAPI + Uvicorn):
   - Runs `alembic upgrade head` automatically via `backend/entrypoint.sh`.
   - Seeds the 4 clearly synthetic demo accounts (`employee`, `agent`, `hr`, `admin`) **only when `APP_ENV=development`**.
   - Mounts `./data`, `./experiments`, `./backend/ml_artifacts` (read-only), `./mlflow`, and persistent HuggingFace cache volume `hf_cache`.
   - Exposes `http://localhost:8000` (`GET /api/health` healthcheck).
3. **`frontend`** (React Vite production build served by Nginx):
   - Serves the SPA on `http://localhost:5173` (host port `5173` -> container port `80`).
   - Proxies `/api/*` directly to `http://backend:8000`, avoiding cross-origin issues in production.

### Optional: Start MLflow UI Profile
To also browse Phase 8/10 experiment runs at `http://localhost:5000`:

```powershell
docker compose --profile mlflow up --build
```

### Trained Ticket Classifier Artifacts
Large binaries (`*.joblib`) are excluded from Git via `.gitignore`. Before running with `CLASSIFIER_BACKEND=ml`, ensure `backend/ml_artifacts/ticket_classifier/v1/` exists locally by training once:

```powershell
.\backend\.venv\Scripts\python.exe experiments\classification\train_ticket_models.py
```

If you want to run without training first, set `CLASSIFIER_BACKEND=stub` in `.env`.

### Stop & Reset
```powershell
docker compose down          # stop containers, keep Postgres & HF cache volumes
docker compose down -v       # stop containers AND wipe named volumes
```

---

## 2. Environment Variables Reference

| Variable | Default / Example | Purpose |
|---|---|---|
| `APP_ENV` | `development` / `production` | Controls synthetic user seeding and startup security checks. |
| `DATABASE_URL` | `postgresql+psycopg://...` | SQLAlchemy connection string (overridden to `@postgres:5432` inside Compose). |
| `JWT_SECRET_KEY` | `<random-64-char-hex>` | **Required** non-default strong secret whenever `APP_ENV != development`. |
| `CORS_ORIGINS` | `http://localhost:5173` | Allowed browser origins for FastAPI CORS middleware. |
| `GROQ_API_KEY` | *(blank in repo)* | API key for the default `GroqLLM` provider (never commit or bake into images). |
| `LLM_PROVIDER` / `LLM_MODEL` | `groq` / `openai/gpt-oss-20b` | Provider-agnostic LLM configuration. |
| `EMBEDDING_MODEL` / `EMBEDDING_DIMENSION` | `sentence-transformers/all-MiniLM-L6-v2` / `384` | Dense embedding model + vector column width. |
| `RETRIEVAL_MODE` | `hybrid_rerank` | One of `vector`, `keyword`, `hybrid`, `hybrid_rerank`. |
| `RERANKER_MODEL` | `cross-encoder/ms-marco-MiniLM-L-6-v2` | Cross-encoder reranker model. |
| `CLASSIFIER_BACKEND` | `ml` | `ml` (scikit-learn joblib artifacts) or `stub` (rule-based fallback). |
| `RATE_LIMIT_ENABLED` | `true` | Enables sliding-window rate limits (use Redis in multi-worker prod). |
| `MAX_UPLOAD_SIZE_MB` | `10` | Max document upload size checked in Nginx (`15m`) and FastAPI (`10 MB`). |

### Generating a Strong `JWT_SECRET_KEY`
**PowerShell:**
```powershell
.\backend\.venv\Scripts\python.exe -c "import secrets; print(secrets.token_hex(32))"
```

---

## 3. Production Security Checklist
Before exposing the platform outside localhost:
1. Set `APP_ENV=production` — this **disables automatic synthetic user seeding** in `backend/entrypoint.sh` and enforces startup validation in `backend/app/config.py`.
2. Set a unique, high-entropy `JWT_SECRET_KEY` (the backend refuses to boot in non-development mode if it detects the default placeholder secret).
3. Restrict `CORS_ORIGINS` strictly to your deployed frontend origin (for example, `https://support.example.com`).
4. Terminate TLS (HTTPS) in front of Nginx (Caddy, Cloudflare, or cloud platform load balancer).
5. Replace the in-process `rate_limit.py` memory store with Redis if running multiple Uvicorn workers (`--workers > 1`).
6. Keep `.env` out of Git and Docker build contexts (`.dockerignore` already excludes `.env*`).

---

## 4. Free-Tier Cloud Deployment Option

Because `sentence-transformers` + `torch` require ~1–2 GB RAM when loaded alongside FastAPI, free micro instances (512 MB RAM) will OOM if running local dense embeddings. Recommended low-cost / free-tier architectures:

### Option A: Single Linux VM (Oracle Cloud Always-Free ARM / Azure Student / EC2)
1. Provision an Ubuntu VM (`>= 2 vCPU, 4 GB RAM` recommended for local SentenceTransformers + CrossEncoder).
2. Install Docker + Compose plugin (`docker compose version`).
3. Clone the repository, copy `.env.example` to `.env`, set `APP_ENV=production`, a generated `JWT_SECRET_KEY`, `GROQ_API_KEY`, and your domain in `CORS_ORIGINS`.
4. Run `docker compose up -d --build` behind Nginx/Caddy with Let's Encrypt HTTPS.

### Option B: Managed Postgres (`pgvector`) + PaaS Containers (Neon/Supabase + Render/Railway/Fly)
1. **Database:** Create a free PostgreSQL database with `pgvector` enabled on **Neon** or **Supabase**, copy the `postgresql+psycopg://...` connection string into `DATABASE_URL`, and run `alembic upgrade head`.
2. **Backend:** Deploy `backend/Dockerfile` to **Railway**, **Fly.io**, or **Render** (choose a plan with at least 2 GB RAM for PyTorch + HuggingFace models, or mount persistent disk for `/root/.cache/huggingface`), setting env vars (`APP_ENV=production`, `JWT_SECRET_KEY`, `GROQ_API_KEY`, `CORS_ORIGINS`).
3. **Frontend:** Build `frontend/` (`VITE_API_BASE_URL=https://<your-backend-host>`) as a static site on **Vercel**, **Cloudflare Pages**, or **Render Static Sites** (with SPA rewrite rule `/* -> /index.html`).
