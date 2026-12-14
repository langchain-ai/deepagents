FROM python:3.12-slim

# Bake Python dependencies into the container image rather than installing
# virtual environments onto the mounted NFS volume at runtime.
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    HOME=/tmp

WORKDIR /app

RUN groupadd --gid 1000 agent \
    && useradd --uid 1000 --gid 1000 --create-home --home-dir /tmp agent

COPY pyproject.toml agent.py ./
RUN pip install --no-cache-dir .

USER 1000:1000

ENTRYPOINT ["python", "/app/agent.py"]
