# Dockerfile

FROM python:3.11-slim

# Sistem bağımlılıklarını yükle (Prophet ve bilimsel paketler için gerekli)
RUN apt-get update && apt-get install -y \
    build-essential \
    make \
    git \
    && rm -rf /var/lib/apt/lists/*

# Çalışma dizinini ayarla
WORKDIR /app

# Requirements dosyasını kopyala ve bağımlılıkları yükle
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Uygulama dosyalarını kopyala
COPY . .

# Firebase credentials için environment variable
ENV FIREBASE_CREDENTIALS_PATH=/app/firebase-credentials.json

# Port'u expose et
EXPOSE 8000

# Uygulamayı başlat
CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8000"]


# docker-compose.yml

