FROM ghcr.io/astral-sh/uv:0.11 AS uv

FROM python:3.12-slim
COPY --from=uv /uv /bin/uv

WORKDIR /app
ENV PORTOPT_CACHE=/tmp/portopt PYTHONUNBUFFERED=1 UV_COMPILE_BYTECODE=1 UV_LINK_MODE=copy \
    PATH=/app/.venv/bin:$PATH

# The same locked versions that the tests use. Installed first, so a code change is a quick build.
COPY pyproject.toml uv.lock README.md LICENSE ./
RUN uv sync --locked --no-dev --no-install-project --no-cache
COPY src ./src
RUN uv sync --locked --no-dev --no-editable --no-cache
COPY app.py ./
COPY views ./views
COPY .streamlit ./.streamlit
COPY static ./static

RUN useradd --create-home appuser
USER appuser
EXPOSE 8501
HEALTHCHECK CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8501/_stcore/health')"
CMD ["streamlit", "run", "app.py", "--server.address=0.0.0.0", "--server.port=8501", "--server.headless=true"]
