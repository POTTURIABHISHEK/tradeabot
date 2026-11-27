# =============================================================================
# Abhi-Trading NSE Paper Agent  –  Production Dockerfile (AWS / Linux)
# =============================================================================
# Two-stage build:
#   Stage 1 (builder): installs Python packages into an isolated prefix.
#   Stage 2 (runtime): copies only the wheels + app source, nothing else.
#
# Build:   docker build -t abhi-trading .
# Run:     docker compose up -d --build
# =============================================================================

# ── Stage 1: dependency builder ──────────────────────────────────────────────
FROM python:3.12-slim AS builder

ENV DEBIAN_FRONTEND=noninteractive

WORKDIR /build

# Copy dependency manifest first so this expensive layer is cached
# separately from the source code — a code-only change skips pip entirely.
COPY requirements.txt .

RUN pip install --no-cache-dir --prefix=/install -r requirements.txt


# ── Stage 2: lean runtime image ──────────────────────────────────────────────
FROM python:3.12-slim AS runtime

# ---------------------------------------------------------------------------
# 1. TIMEZONE  — The entire trading logic (candle alignment, session windows,
#    square-off at 15:15, watchdog schedules) depends on IST (Asia/Kolkata).
#    Setting TZ here makes Python's datetime.now() return IST even without
#    tzinfo arguments, matching the backtester and live-scanner behaviour.
# ---------------------------------------------------------------------------
ENV TZ=Asia/Kolkata \
    DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONPATH=/app

RUN apt-get update && apt-get install -y --no-install-recommends \
        tzdata \
        # curl: used by HEALTHCHECK and watchdog internet probe
        curl \
        # procps: provides 'ps', used by watchdog to detect crashed processes
        procps \
    && ln -snf /usr/share/zoneinfo/$TZ /etc/localtime \
    && echo "$TZ" > /etc/timezone \
    && rm -rf /var/lib/apt/lists/*

# ---------------------------------------------------------------------------
# 2. SECURITY — Non-root user.
#    Running as root inside the container means any exploited dependency has
#    full container root.  We drop to uid:gid 1001 (no login shell).
# ---------------------------------------------------------------------------
RUN groupadd --gid 1001 trading && \
    useradd  --uid 1001 --gid trading --no-create-home --shell /bin/false trading

# ---------------------------------------------------------------------------
# 3. DIRECTORY LAYOUT
#    /app              → application source (read-only at runtime)
#    /app/output       → trade journals, watchdog state, daily reports (volume)
#    /app/market_data  → OHLCV CSVs and NSE files (volume)
#    /app/secret_store → kept for compatibility; on Linux secrets come from env
#    /app/logs         → container stdout log files (volume)
# ---------------------------------------------------------------------------
WORKDIR /app

# Pull pre-built Python wheels from the builder stage
COPY --from=builder /install /usr/local

# Copy application source (only what .dockerignore allows through)
COPY --chown=trading:trading nse_agent ./nse_agent
COPY --chown=trading:trading tests      ./tests

# Pre-create every directory the app will ever write to.
# Without this the app crashes on first run trying to open files in
# directories that don't yet exist in the container layer.
RUN mkdir -p output/live \
             market_data/bhav/raw \
             market_data/daily_index \
             market_data/fo \
             market_data/15m \
             market_data/60m \
             market_data/daily \
             secret_store \
             logs \
    && chown -R trading:trading /app

# ---------------------------------------------------------------------------
# 4. Drop to non-root for all subsequent layers and at runtime.
# ---------------------------------------------------------------------------
USER trading

# ---------------------------------------------------------------------------
# 5. PORT — 8877 is the dashboard port.
#    Actual host binding is in docker-compose.yml (127.0.0.1:8877) so it
#    is only reachable from Nginx, not directly from the internet.
# ---------------------------------------------------------------------------
EXPOSE 8877

# ---------------------------------------------------------------------------
# 6. HEALTHCHECK
#    Hits /login (always HTTP 200) so Docker marks the container UNHEALTHY
#    if the HTTP server hangs — giving operators a clear signal to investigate.
# ---------------------------------------------------------------------------
HEALTHCHECK --interval=30s --timeout=5s --retries=3 --start-period=20s \
    CMD curl -sf http://localhost:8877/login > /dev/null || exit 1

# ---------------------------------------------------------------------------
# 7. ENTRYPOINT
#    --host 0.0.0.0  makes the HTTP server listen on all container interfaces.
#    This is safe because:
#      a) The Docker compose binding is 127.0.0.1:8877 (not 0.0.0.0:8877),
#         so the port is only reachable from the same EC2 host.
#      b) Nginx (port 80/443) is the only public entry point.
#    Exec form (array) so SIGTERM from `docker stop` goes directly to Python
#    for a clean graceful shutdown and proper trade-state flush.
# ---------------------------------------------------------------------------
CMD ["python", "-m", "nse_agent.webapp", "--host", "0.0.0.0", "--port", "8877"]
