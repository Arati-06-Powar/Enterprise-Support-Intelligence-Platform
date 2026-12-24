#!/bin/sh
set -eu

echo "Applying Alembic database migrations..."
alembic upgrade head

env_lower="$(printf '%s' "${APP_ENV:-development}" | tr '[:upper:]' '[:lower:]')"
if [ "${env_lower}" = "development" ] || [ "${env_lower}" = "dev" ]; then
    echo "APP_ENV=${APP_ENV:-development}: ensuring synthetic dev users are seeded..."
    python -m app.database.seed
else
    echo "APP_ENV=${APP_ENV}: skipping synthetic user seeding."
fi

echo "Starting FastAPI server..."
exec uvicorn app.main:app --host 0.0.0.0 --port 8000
