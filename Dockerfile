# Container for Hugging Face Spaces (Docker SDK) or any container host.
# The demo has no API key configured and never calls an LLM on the owner's behalf.
FROM python:3.12-slim
COPY --from=ghcr.io/astral-sh/uv:0.10.10 /uv /usr/local/bin/uv
WORKDIR /app
ENV UV_LINK_MODE=copy UV_COMPILE_BYTECODE=1 HF_HOME=/app/.cache/hf
COPY pyproject.toml uv.lock README.md LICENSE ./
COPY src ./src
RUN uv sync --locked --no-dev
COPY app ./app
COPY config ./config
COPY kb ./kb
COPY results ./results
COPY .streamlit ./.streamlit
# Download the encoder at build time so the app starts quickly.
RUN uv run python -c "from sentence_transformers import SentenceTransformer as S; S('BAAI/bge-small-en-v1.5')"
EXPOSE 7860
CMD ["uv", "run", "--no-dev", "streamlit", "run", "app/streamlit_app.py", "--server.port=7860", "--server.address=0.0.0.0"]
