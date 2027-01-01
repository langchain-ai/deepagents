# Each task's environment (copied there by `main.py --populate`, next to that task's sessions.json).
# threadfs-x86_64-musl.tar.gz is a static build of threadfs, the experimental FUSE mount of Agent
# Server threads (source: langchainplus experimental/hntrl/threadfs @ d369c82). Rebuild with
# `cargo build --release --target x86_64-unknown-linux-musl` and tar the binary as `threadfs`.
FROM python:3.12-slim
RUN apt-get update \
    && apt-get install -y --no-install-recommends ca-certificates curl ripgrep sqlite3 \
    && rm -rf /var/lib/apt/lists/*
# The message-store Agent Server each trial boots on localhost:2024 and seeds from /task/sessions.json.
RUN python -m venv /opt/server && /opt/server/bin/pip install --no-cache-dir "langgraph-cli[inmem]==0.4.45"
COPY graph.py langgraph.json /opt/server/app/
ADD threadfs-x86_64-musl.tar.gz /usr/local/bin/
COPY sessions.json /task/sessions.json
