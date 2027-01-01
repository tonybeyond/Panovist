# Only used to install: it is mounted for the steps that need it and stays out of the image.
FROM ghcr.io/astral-sh/uv:0.14.0 AS uv

FROM python:3.15-slim

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PANOVIST_DATA_DIR=/data PATH=/app/.venv/bin:$PATH
WORKDIR /app
RUN useradd --uid 1000 --create-home panovist \
    && mkdir /data && chown panovist:panovist /data

# The exact versions of uv.lock, those the tests ran with. The build fails when the file does not match pyproject.toml.
ARG UV_PYTHON=/usr/local/bin/python UV_PYTHON_DOWNLOADS=never UV_NO_CACHE=1 UV_COMPILE_BYTECODE=1
COPY pyproject.toml uv.lock ./
RUN --mount=from=uv,source=/uv,target=/bin/uv uv sync --locked --no-dev --no-install-project
COPY README.md LICENSE ./
COPY src ./src
RUN --mount=from=uv,source=/uv,target=/bin/uv uv sync --locked --no-dev --no-editable

USER panovist
VOLUME /data
EXPOSE 8080
HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 \
  CMD ["python", "-c", "import urllib.request,sys; sys.exit(0 if urllib.request.urlopen('http://127.0.0.1:8080/health', timeout=4).status == 200 else 1)"]
# Last, so that a new commit does not rebuild the layers above.
ARG PANOVIST_COMMIT=""
ENV PANOVIST_COMMIT=$PANOVIST_COMMIT
CMD ["panovist", "serve", "--host", "0.0.0.0", "--port", "8080"]
