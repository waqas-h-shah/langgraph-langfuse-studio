FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    MODEL_PROVIDER=fake \
    CHECKPOINT_BACKEND=sqlite \
    CHECKPOINT_PATH=/app/.studio/checkpoints.sqlite

WORKDIR /app

RUN useradd --create-home --uid 10001 studio

COPY pyproject.toml README.md LICENSE ./
COPY src ./src
COPY prompts ./prompts
COPY data ./data

RUN pip install --no-cache-dir . \
    && mkdir -p /app/.studio \
    && chown -R studio:studio /app

USER studio

EXPOSE 8000

CMD ["uvicorn", "studio.api.app:app", "--host", "0.0.0.0", "--port", "8000"]
