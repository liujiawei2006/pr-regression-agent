FROM python:3.11-slim
RUN pip install --no-cache-dir pytest==8.4.2 python-dotenv langchain-openai
COPY docker/pytest_probe.py /opt/pytest_probe.py
ENV PYTHONDONTWRITEBYTECODE=1 PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 PYTHONPATH=/app PYTHONUTF8=1
WORKDIR /app
USER 65534:65534
ENTRYPOINT ["python", "/opt/pytest_probe.py"]
