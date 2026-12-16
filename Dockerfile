FROM python:3.11-slim

RUN pip install --no-cache-dir "pandas>=3.0.5,<4" numpy scikit-learn
docker build -t csv-agent:latest .