# resipsc v2.0.0 — hardened Dockerfile for production
# Production build: docker build -t resipsc:2.0.0 .
# Run (non-root):   docker run -p 3000:3000 --user 1000:1000 \
#   -e AUTH_SECRET=<secret> -e RESIPSC_ADMIN_CODE=<code > resipsc:2.0.0

# =============================================================================
# STAGE 1: Node runtime binary & builder
# =============================================================================
FROM node:20-slim AS builder
WORKDIR /app

COPY package.json package-lock.json ./
RUN npm ci

COPY tsconfig.json next.config.ts postcss.config.mjs tailwind.config.ts ./
COPY components.json ./
COPY public ./public
COPY src ./src
COPY prisma ./prisma

ENV NEXT_TELEMETRY_DISABLED=1
RUN npm run build

# =============================================================================
# STAGE 2: Python dependencies
# =============================================================================
FROM python:3.12-slim AS py-deps
WORKDIR /app
COPY requirements.txt ./
RUN --mount=type=cache,target=/root/.cache/pip \
    pip install --no-cache-dir -r requirements.txt

# =============================================================================
# STAGE 3: Production runtime
# =============================================================================
FROM python:3.12-slim AS production
WORKDIR /app

# Security: Create non-root user matching UID/GID 1000
RUN groupadd -g 1000 -r resipsc && useradd -u 1000 -r -g resipsc -d /app -s /bin/bash resipsc

RUN apt-get update && apt-get install -y --no-install-recommends \
    curl \
    ca-certificates \
    libgomp1 \
    && rm -rf /var/lib/apt/lists/* \
    && update-ca-certificates

# Copy Node.js runtime (glibc-compatible from node:20-slim)
COPY --from=builder /usr/local/bin/node /usr/local/bin/node

# Copy Python environment from deps stage
COPY --from=py-deps /usr/local/lib/python3.12/site-packages /usr/local/lib/python3.12/site-packages
COPY requirements.txt pyproject.toml ./
COPY --chown=resipsc:resipsc resipsc ./resipsc
COPY --chown=resipsc:resipsc scripts ./scripts
RUN pip install --no-cache-dir --no-deps .

# Copy Next.js standalone build output
COPY --from=builder --chown=resipsc:resipsc /app/.next/standalone ./
COPY --from=builder --chown=resipsc:resipsc /app/.next/static ./.next/static
COPY --from=builder --chown=resipsc:resipsc /app/public ./public
COPY --chown=resipsc:resipsc prisma ./prisma

# Copy runtime model/baseline artifacts without baking mutable local audit/job DBs
COPY --chown=resipsc:resipsc results ./results
RUN mkdir -p /app/db /app/results/qc_reports /app/data/uploads /app/logs /app/tmp \
    && chown -R resipsc:resipsc /app/db /app/results /app/data /app/logs /app/tmp
COPY --chown=resipsc:resipsc db/calibration.db ./db/calibration.db
COPY --chown=resipsc:resipsc data/pbmc3k_raw.h5ad ./data/pbmc3k_raw.h5ad

ENV NODE_ENV=production \
    RESIPSC_ENV=production \
    PORT=3000 \
    HOSTNAME=0.0.0.0 \
    PYTHONUNBUFFERED=1 \
    PYTHONWARNINGS=ignore \
    NEXT_TELEMETRY_DISABLED=1 \
    NODE_OPTIONS="--max-old-space-size=4096"

EXPOSE 3000

USER 1000

HEALTHCHECK --interval=30s --timeout=10s --start-period=10s --retries=3 \
    CMD curl -f http://localhost:3000/api/health || exit 1

CMD ["node", "server.js"]

LABEL security.hardening.phase="3" \
      org.opencontainers.image.source="https://github.com/resipsc/resipsc" \
      org.opencontainers.image.description="ResiPSC v2.0.0 - Residual Pluripotent Stem Cell Detection" \
      org.opencontainers.image.version="2.0.0" \
      org.opencontainers.image.authors="RESiPSC Team" \
      org.opencontainers.image.vendor="RESiPSC" \
      org.opencontainers.image.licenses="MIT"
