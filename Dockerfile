FROM python:3.13-slim

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PANOVIST_DATA_DIR=/data
WORKDIR /app

COPY pyproject.toml README.md LICENSE ./
COPY src ./src
RUN pip install --no-cache-dir . \
    && useradd --uid 1000 --create-home panovist \
    && mkdir /data && chown panovist:panovist /data

USER panovist
VOLUME /data
EXPOSE 8080
HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 \
  CMD ["python", "-c", "import urllib.request,sys; sys.exit(0 if urllib.request.urlopen('http://127.0.0.1:8080/health', timeout=4).status == 200 else 1)"]
# Last, so that a new commit does not rebuild the layers above.
ARG PANOVIST_COMMIT=""
ENV PANOVIST_COMMIT=$PANOVIST_COMMIT
CMD ["panovist", "serve", "--host", "0.0.0.0", "--port", "8080"]
