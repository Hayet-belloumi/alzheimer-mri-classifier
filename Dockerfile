FROM python:3.11-slim

WORKDIR /app
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 TF_CPP_MIN_LOG_LEVEL=3

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Inference only: the dataset is NOT copied (see .dockerignore)
COPY dashboard.py best_model_improved.h5* ./
COPY artifacts/ ./artifacts/

EXPOSE 8501
HEALTHCHECK CMD python -c "import urllib.request;urllib.request.urlopen('http://localhost:8501/_stcore/health')"
CMD ["streamlit", "run", "dashboard.py", "--server.port=8501", "--server.address=0.0.0.0"]
