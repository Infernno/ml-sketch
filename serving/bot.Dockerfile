FROM ghcr.io/astral-sh/uv:0.12.20-python3.13-trixie-slim
WORKDIR /app
COPY pyproject.toml uv.lock ./
RUN uv sync --locked --only-group bot --no-cache --compile-bytecode
COPY fantasy_sketch_classifier/__init__.py fantasy_sketch_classifier/bot.py \
     fantasy_sketch_classifier/client.py ./fantasy_sketch_classifier/
USER 1000
CMD [".venv/bin/python", "-B", "-m", "fantasy_sketch_classifier.bot"]
