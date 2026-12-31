# Stage 1: Build React 19 console
FROM node:22-alpine AS web
WORKDIR /web
COPY web/package.json web/package-lock.json* ./
RUN npm install --no-audit --no-fund
COPY web/ ./
RUN npm run typecheck && npm run build

# Stage 2: Build zero-dependency Rust release binary
FROM rust:1.88-alpine AS builder
RUN apk add --no-cache musl-dev
WORKDIR /src
COPY Cargo.toml ./
COPY src ./src
RUN cargo build --release --bin hnsw-server

# Stage 3: Minimal Alpine runtime (~6 MB total!)
FROM alpine:3.21
RUN addgroup -S app && adduser -S app -G app && mkdir -p /app/data && chown -R app:app /app
WORKDIR /app
COPY --from=builder /src/target/release/hnsw-server /app/hnsw-server
COPY --from=web /web/dist /app/web/dist
ENV HHE_PORT=8095
ENV HHE_SNAPSHOT_PATH=/app/data/index.hnsw
USER app
EXPOSE 8095
CMD ["/app/hnsw-server"]
