# Rootless, digest-pinned container image for reproducible Blitz Contest runs.
# Build: podman build -t blitz-contest:v1 -f Containerfile .
# Run:   podman run --rm blitz-contest:v1

# Pinned uv 0.13.7 (linux/amd64)
FROM ghcr.io/astral-sh/uv:0.13.7@sha256:c7db1d63057f268a8b6da8af9077850a60461f98d23db23c676a82089a050c91 AS uv_bin

# Pinned Rust 1.100 on Debian Bookworm Slim (linux/amd64)
FROM docker.io/library/rust:1.100-slim-bookworm@sha256:7f55bdacb9854ccd96333fc949abd7a6d8b8eff9e0e50463b4980dd2b30eba57

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    UV_LINK_MODE=copy \
    UV_PYTHON_PREFERENCE=only-managed \
    CARGO_TERM_COLOR=always

COPY --from=uv_bin /uv /uvx /usr/local/bin/

# Create unprivileged user for rootless Podman/Docker execution
RUN useradd --create-home --uid 10001 --shell /bin/bash appuser \
    && mkdir -p /workspace \
    && chown -R appuser:appuser /workspace

USER appuser
WORKDIR /workspace

# Copy dependency manifests & lockfiles first for layer caching
COPY --chown=appuser:appuser .python-version pyproject.toml uv.lock Cargo.toml Cargo.lock README.md LICENSE ./
COPY --chown=appuser:appuser crates ./crates
COPY --chown=appuser:appuser python ./python
COPY --chown=appuser:appuser configs ./configs
COPY --chown=appuser:appuser tests ./tests

# Install pinned Python, sync frozen dependencies, and build the Rust PyO3 extension
RUN uv sync --frozen --no-install-project \
    && uv run --no-sync maturin develop --release --locked

ENV PATH="/workspace/.venv/bin:${PATH}"

CMD ["uv", "run", "--frozen", "--no-sync", "pytest", "-v"]
