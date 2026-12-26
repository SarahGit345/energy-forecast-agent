# One container: Node serves the React app and API; it starts the Python agent for each run.
# Build:  docker build -t energy-forecast-agent .
# Run:    docker run -p 7860:7860 -e GROQ_API_KEY=... energy-forecast-agent

# --- 1. build the React app ----------------------------------------------------
FROM node:22-slim AS web
WORKDIR /app/web
COPY web/package.json web/package-lock.json ./
RUN npm ci --no-audit --no-fund
COPY web/ ./
RUN npm run build && npm prune --omit=dev

# --- 2. runtime: Python for the agent, plus the Node binary for the server ------
FROM python:3.13-slim
# The Node binary needs the C++ runtime libraries, which slim images may not include.
RUN apt-get update && apt-get install -y --no-install-recommends libstdc++6 \
    && rm -rf /var/lib/apt/lists/*
COPY --from=web /usr/local/bin/node /usr/local/bin/node

RUN useradd -m -u 1000 user
WORKDIR /app
COPY requirements-serve.txt .
RUN pip install --no-cache-dir -r requirements-serve.txt

COPY --chown=user agent/ agent/
COPY --chown=user forecast/ forecast/
COPY --chown=user data/synthetic/ data/synthetic/
COPY --chown=user data/processed/forecasts.sqlite data/processed/forecasts.sqlite
COPY --chown=user reports/*.png reports/agent_eval_results.json reports/agent_eval_hard_results.json reports/
COPY --chown=user --from=web /app/web /app/web
RUN mkdir -p reports/web_runs && chown -R user /app/reports

USER user
# Public-demo defaults; override any of them with -e or the host's settings.
ENV PYTHON=python \
    PORT=7860 \
    PUBLIC_MODE=1 \
    LLM_PROVIDER=groq \
    GROQ_MODEL=openai/gpt-oss-120b \
    MPLCONFIGDIR=/tmp/matplotlib \
    PYTHONUNBUFFERED=1
EXPOSE 7860
CMD ["node", "web/server/index.js"]
