# resipsc v2.0.0 — hardened Dockerfile for production
# Production build: docker build -f Dockerfile.hardened -t resipsc:2.0.0 .
# Run (non-root):   docker run -p 3000:3000 --user 1000:1000 resipsc:2.0.0

# =============================================================================
# STAGE 1: Build dependencies
# =============================================================================
FROM node:20-alpine AS build-deps
RUN apk add --no-cache python3 py3-pip build-base

WORKDIR /app
COPY package.json bun.lock ./
RUN npm ci --omit dev && npm cache clean --force

# =============================================================================
# STAGE 2: Python dependencies
# =============================================================================
FROM python:3.12-slim AS py-deps
WORKDIR /app
COPY requirements.txt ./
RUN --mount=type=cache,target=/root/.cache/pip \
    pip install --no-cache-dir -r requirements.txt

# =============================================================================
# STAGE 3: Build time
# =============================================================================
FROM node:20-alpine AS builder
WORKDIR /app

# Install build tools
RUN apk add --no-cache python3 py3-pip build-base git curl

# Copy dependencies
COPY package.json bun.lock ./
RUN npm ci

# Copy source for TypeScript compilation
COPY tsconfig.json next.config.ts postcss.config.mjs tailwind.config.ts ./
COPY components.json ./
COPY public ./public
COPY src ./src
COPY resipsc ./resipsc
COPY scripts ./scripts
COPY prisma ./prisma

# Build Next.js app
RUN npm run build

# =============================================================================
# STAGE 4: Production runtime
# =============================================================================
FROM python:3.12-slim AS production
WORKDIR /app

# Security: Create non-root user
RUN groupadd -r resipsc && useradd -r -g resipsc -G AUDIO,VID -d /app -s /bin/bash resipsc

# Install only essential runtime packages
RUN apt-get update && apt-get install -y --no-install-recommends \
    curl \
    ca-certificates \
    && rm -rf /var/lib/apt/lists/* \
    && update-ca-certificates

# Copy Python environment from deps stage
COPY --from=py-deps /usr/local/lib/python3.12/site-packages /usr/local/lib/python3.12/site-packages
COPY requirements.txt pyproject.toml ./
COPY resipsc ./resipsc
COPY scripts ./scripts

# Copy Node environment (production only)
COPY --from=build-deps /app/node_modules ./node_modules
COPY --from=builder /app/.next ./.next

# Copy application source
COPY --chown=resipsc:resipsc public ./public
COPY --chown=resipsc:resipsc src ./src
COPY --chown=resipsc:resipsc prisma ./prisma
COPY --chown=resipsc:resipsc package.json ./
COPY --chown=resipsc:resipsc tsconfig.json ./
COPY --chown=resipsc:resipsc next.config.ts ./

# Copy data, db, results with proper ownership
COPY --chown=resipsc:resipsc results ./results
COPY --chown=resipsc:resipsc db ./db
COPY --chown=resipsc:resipsc data ./data 2>/dev/null || mkdir -p /app/data && chown resipsc:resipsc /app/data

# Install Python package (production mode)
COPY --chown=resipsc:resipsc . .
RUN pip install --no-cache-dir --no-deps .

# Environment variables for production
ENV NODE_ENV=production \
    PYTHONUNBUFFERED=1 \
    PYTHONWARNINGS=ignore \
    NEXT_TELEMETRY_DISABLED=1 \
    NODE_OPTIONS="--max-old-space-size=4096"

# Create necessary directories with proper permissions
RUN mkdir -p /app/logs /app/tmp \
    && chown -R resipsc:resipsc /app/logs /app/tmp

# Set read-only root filesystem (optional, uncomment if needed)
# VOLUME ["/app/logs", "/app/tmp"]

# Expose port
EXPOSE 3000

# Security: Drop privileges
USER 1000

# Health check
HEALTHCHECK --interval=30s --timeout=10s --start-period=5s --retries=3 \
    CMD curl -f http://localhost:3000/api/health || exit 1

# Start command - use production server, not dev
CMD ["node", ".next/server.js"]

# Label for version tracking
LABEL security.hardening.phase="3"

# Labels for security scanning
LABEL org.opencontainers.image.source="https://github.com/resipsc/resipsc" \
      org.opencontainers.image.description="ResiPSC v2.0.0 - Residual Pluripotent Stem Cell Detection" \
      org.opencontainers.image.version="2.0.0" \
      org.opencontainers.image.authors="RESiPSC Team" \
      org.opencontainers.image.vendor="RESiPSC" \
      org.opencontainers.image.licenses="MIT"