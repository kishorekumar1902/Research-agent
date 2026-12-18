FROM python:3.12-slim

RUN pip install --no-cache-dir httpx==0.28.1

WORKDIR /app
COPY src/research_agent/sandbox_runtime/policy.py \
     src/research_agent/sandbox_runtime/cleantext.py \
     src/research_agent/sandbox_runtime/fetch.py /app/

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
USER 65534
ENTRYPOINT []
