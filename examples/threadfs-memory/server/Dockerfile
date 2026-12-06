# The Agent Server that holds every LongMemEval session as a thread (`infra.py server`).
FROM python:3.12-slim
RUN pip install --no-cache-dir "langgraph-cli[inmem]==0.4.45"
COPY graph.py langgraph.json /server/
WORKDIR /server
