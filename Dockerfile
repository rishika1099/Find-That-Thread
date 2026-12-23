# Demo image: synthetic data only, LSA embeddings (no model download), web UI on $PORT.
FROM python:3.11-slim

WORKDIR /app
COPY pyproject.toml README.md ./
COPY ftt ./ftt
RUN pip install --no-cache-dir . \
 && ftt synth --out /app/data/synth \
 && ftt index --data /app/data/synth --index /app/data/index --embedder lsa

ENV PORT=8080
CMD ["sh", "-c", "ftt serve --index /app/data/index --host 0.0.0.0 --port ${PORT}"]
