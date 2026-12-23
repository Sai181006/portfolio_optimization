FROM python:3.12-slim

WORKDIR /app
ENV PORTOPT_CACHE=/tmp/portopt PYTHONUNBUFFERED=1

COPY pyproject.toml README.md LICENSE ./
COPY src ./src
RUN pip install --no-cache-dir .
COPY app.py ./
COPY views ./views
COPY .streamlit ./.streamlit

RUN useradd --create-home appuser
USER appuser
EXPOSE 8501
HEALTHCHECK CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8501/_stcore/health')"
CMD ["streamlit", "run", "app.py", "--server.address=0.0.0.0", "--server.port=8501", "--server.headless=true"]
