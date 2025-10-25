FROM python:3.13.5-slim

WORKDIR /app

COPY packages.txt ./

RUN apt-get update && apt-get install -y \
    build-essential \
    curl \
    git \
    && cat packages.txt | xargs apt-get install -y \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt ./
RUN pip3 install --no-cache-dir -r requirements.txt

COPY app.py .
COPY faiss_index/ ./faiss_index/

EXPOSE 8501

HEALTHCHECK CMD curl --fail http://localhost:8501/_stcore/health

ENTRYPOINT ["streamlit", "run", "app.py", "--server.port=8501", "--server.address=0.0.0.0"]