# Pinned interpreter image. Zero third-party Python packages are installed, so the
# image content is fully determined by this tag + the repository at a given SHA.
# For byte-for-byte reproducibility, pin the digest too, e.g.
#   FROM python:3.12.8-slim-bookworm@sha256:<digest from `docker inspect`>
FROM python:3.12.8-slim-bookworm

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONHASHSEED=0 \
    PYTHONPATH=/app/src

WORKDIR /app
COPY pyproject.toml README.md ./
COPY src ./src
COPY tests ./tests

# Build gate: the image is not produced unless the full invariant suite passes.
RUN python -m unittest discover -s tests -t . -q

RUN useradd --create-home --uid 10001 apms && mkdir -p /app/reports && chown -R apms /app
USER apms

ENTRYPOINT ["python", "-m", "apms"]
CMD ["run", "--seed", "42", "--clients", "50", "--days", "504", "--scenario", "base", "--out", "/app/reports"]
