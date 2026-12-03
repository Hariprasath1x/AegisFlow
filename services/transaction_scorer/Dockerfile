# Build context: repository root (`docker build -f services/transaction_scorer/Dockerfile .`)
FROM python:3.12-slim
WORKDIR /app
COPY services/transaction_scorer/requirements.txt ./requirements.txt
RUN pip install --no-cache-dir -r requirements.txt
COPY ml/src/ ./ml/src/
COPY services/transaction_scorer/src/ ./src/
ENV PYTHONPATH=/app/ml/src PYTHONUNBUFFERED=1
CMD ["python", "-m", "src.scorer"]
