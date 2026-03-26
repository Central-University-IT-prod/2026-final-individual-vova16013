#!/bin/bash
set -e

echo "Инициализация DVC..."
# Инициализируем DVC (игнорируем ошибку, если уже инициализирован)
dvc init --no-scm || true

# Настраиваем S3 (MinIO) как удаленное хранилище
dvc remote add -d minio s3://dvc-storage -f
dvc remote modify minio endpointurl http://minio:9000
dvc remote modify minio access_key_id minioadmin
dvc remote modify minio secret_access_key minioadmin

echo "Запуск сервиса..."
# Передаем управление команде из CMD (uvicorn)
exec "$@"