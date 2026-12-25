FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    GLOG_minloglevel=3 \
    TF_CPP_MIN_LOG_LEVEL=3 \
    HOST=0.0.0.0 \
    PORT=10000

RUN apt-get update && apt-get install -y --no-install-recommends \
    libglib2.0-0 \
    libgl1 \
    libegl1 \
    libgles2 \
    libgomp1 \
    libsm6 \
    libxext6 \
    libxrender1 \
    libx11-6 \
    fonts-dejavu-core \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY main.py web_app.py README.md ./
COPY portrait_ascii ./portrait_ascii
COPY web ./web
COPY models ./models
COPY samples ./samples

EXPOSE 10000

CMD ["python", "web_app.py", "--host", "0.0.0.0"]
