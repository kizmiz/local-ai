# Stdlib-only container for the API key manager, /keys Web UI, and streaming OpenAI proxy.
FROM python:3.12-slim

RUN useradd --create-home --uid 1000 localai \
    && mkdir -p /app /data \
    && chown -R localai:localai /app /data

WORKDIR /app
COPY --chown=localai:localai key_manager.py /app/key_manager.py

USER localai
VOLUME ["/data"]
EXPOSE 30000

# Default entrypoint allows both:
#   server: docker compose up -d
#   CLI:    docker compose exec key-manager issue --name alice
ENTRYPOINT ["python3", "/app/key_manager.py", "--db", "/data/keys.db"]
CMD ["serve", "--host", "0.0.0.0", "--port", "30000", "--upstream-host", "sglang", "--upstream-port", "30001"]
