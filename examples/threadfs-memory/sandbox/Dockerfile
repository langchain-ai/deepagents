# The trial sandbox (`infra.py snapshot`): a shell, search tools, and threadfs. No dataset and no
# answers: each trial mounts only its question's sessions, and Harbor uploads /tests (the judge
# and the gold answer) after the agent has finished.
FROM debian:bookworm-slim
RUN apt-get update \
    && apt-get install -y --no-install-recommends ca-certificates curl python3 ripgrep sqlite3 \
    && rm -rf /var/lib/apt/lists/*
COPY threadfs /usr/local/bin/threadfs
