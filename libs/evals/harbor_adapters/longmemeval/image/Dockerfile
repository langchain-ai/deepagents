# Base image for LongMemEval threadfs-memory tasks (harbor_adapters.longmemeval.main.BASE_IMAGE).
# Each task adds only its own sessions.json. The context needs a static `threadfs` binary:
#   cargo build --release --target x86_64-unknown-linux-musl   # in langchainplus experimental/hntrl/threadfs
#   cp target/x86_64-unknown-linux-musl/release/threadfs <this dir>
#   docker build --platform linux/amd64 -t ghcr.io/hntrl/threadfs-memory:1 . && docker push ghcr.io/hntrl/threadfs-memory:1
FROM python:3.12-slim
RUN apt-get update \
    && apt-get install -y --no-install-recommends ca-certificates curl ripgrep sqlite3 \
    && rm -rf /var/lib/apt/lists/*
# The message-store Agent Server each trial boots on localhost:2024 and seeds from /task/sessions.json.
RUN python -m venv /opt/server && /opt/server/bin/pip install --no-cache-dir "langgraph-cli[inmem]==0.4.45"
COPY graph.py langgraph.json /opt/server/app/
COPY threadfs /usr/local/bin/threadfs
