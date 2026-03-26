import os
import json
from fastapi import APIRouter, BackgroundTasks, HTTPException
from typing import Dict, Any
# Добавить в api.py
import mlflow
from mlflow.tracking import MlflowClient
from datetime import datetime

from app.schemas import (
    BatchRequest, CommitRequest, LookalikeRequest, 
    LookalikeBatchRequest, StatusResponse, LookalikeResponse
)
from app.state import app_state
from app.pipeline.orchestrator import run_pipeline_background

# ИМПОРТИРУЕМ НАШ ПРЕДИКТОР
from app.pipeline.predictor import LookalikePredictor

router = APIRouter()

# Инициализируем предиктор при старте. 
# Если моделей еще нет (первый запуск), он просто загрузится "пустым"
predictor = LookalikePredictor(models_dir="models", data_dir="data/app_storage/current")

# Папка, куда будем складывать сырые батчи
INCOMING_DIR = "data/app_storage/incoming"
os.makedirs(INCOMING_DIR, exist_ok=True)

@router.get("/ready")
async def get_ready():
    app_state.update_status(ready=True) 
    return {"status": "ok"}

@router.post("/data/batch")
async def receive_batch(request: BatchRequest):
    valid_tables = [
        "people", "segments", "transaction", "offer", "merchant", 
        "financial_account", "offer_seens", "offer_activation", "offer_reward", "receipts"
    ]
    if request.table not in valid_tables:
        raise HTTPException(status_code=400, detail="Unknown table")

    # Создаем папку под конкретную версию данных (например: data/app_storage/incoming/v1)
    version_dir = os.path.join(INCOMING_DIR, request.version)
    os.makedirs(version_dir, exist_ok=True)

    # Имя файла включает имя таблицы и номер батча
    file_path = os.path.join(version_dir, f"{request.table}_{request.batch_id}.json")
    
    # Сохраняем records в файл. 
    # Это решает проблему race conditions и гарантирует идемпотентность
    try:
        with open(file_path, "w", encoding="utf-8") as f:
            json.dump(request.records, f)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to save batch: {str(e)}")

    return {
        "status": "accepted", 
        "table": request.table, 
        "batch_id": request.batch_id
    }

@router.post("/data/commit")
async def commit_data(request: CommitRequest, background_tasks: BackgroundTasks):
    tables_received = [
        "people", "segments", "transaction", "offer", "merchant", 
        "financial_account", "offer_seens", "offer_activation", "offer_reward", "receipts"
    ]
    
    # Запускаем пайплайн в фоне, передавая версию
    background_tasks.add_task(run_pipeline_background, request.version)
    
    return {"status": "accepted", "tables_received": tables_received}

@router.get("/status", response_model=StatusResponse)
async def get_status():
    return app_state.get_status()

@router.post("/lookalike", response_model=LookalikeResponse)
async def lookalike(request: LookalikeRequest):
    # Пытаемся получить предсказания
    try:
        # Для соблюдения fail-soft можно обновлять класс предиктора 
        # при появлении новых версий моделей, но пока берем текущий инстанс
        result = predictor.predict(request.merchant_id, request.offer_id, request.top_n)
        
        return {
            "merchant_id": request.merchant_id,
            "offer_id": request.offer_id,
            "audience": result.get("audience", []),
            "audience_size": len(result.get("audience", [])),
            "model_version": app_state.get_status()["model_version"],
            "reasons": result.get("reasons", [])
        }
    except ValueError as e:
        # Если модель еще не обучена, возвращаем пустой ответ
        return {
            "merchant_id": request.merchant_id,
            "offer_id": request.offer_id,
            "audience": [],
            "audience_size": 0,
            "model_version": app_state.get_status()["model_version"],
            "reasons": []
        }
    except Exception as e:
        # Не роняем сервис 500-й ошибкой (требование стабильности)
        raise HTTPException(status_code=400, detail=str(e))

@router.post("/lookalike/batch")
async def lookalike_batch(request: LookalikeBatchRequest):
    results = []
    for req in request.requests:
        # Переиспользуем логику
        dummy_res = await lookalike(req)
        results.append(dummy_res)
    return {"results": results}

@router.get("/model/info")
async def get_model_info():
    # Заглушка, позже свяжем с MLflow
    return {
        "model_name": "lookalike-cf",
        "model_version": app_state.get_status()["model_version"],
        "trained_on": app_state.get_status()["data_version"],
        "features_count": 47,
        "train_metrics": {"precision_at_100": 0.42}
    }

@router.get("/monitoring/drift")
async def get_drift_info():
    return app_state.last_drift_report

@router.get("/monitoring/data-quality")
async def get_data_quality():
    return app_state.last_quality_report

@router.get("/experiments")
async def get_experiments():
    try:
        client = MlflowClient()
        experiments = client.search_experiments()
        if not experiments:
            return {"experiments": []}
            
        # Берем первый доступный эксперимент (по умолчанию "0")
        exp_id = experiments[-1].experiment_id
        
        # Получаем все запуски, сортируем по времени (новые сверху)
        runs = client.search_runs(experiment_ids=[exp_id], order_by=["start_time DESC"])
        
        results = []
        for run in runs:
            version = run.data.params.get("data_version", "unknown")
            results.append({
                "run_id": run.info.run_id,
                "data_version": version,
                "model_version": f"{version}_model",
                "metrics": run.data.metrics,
                "params": run.data.params,
                # MLflow хранит время в миллисекундах, переводим в ISO
                "timestamp": datetime.fromtimestamp(run.info.start_time / 1000.0).isoformat()
            })
            
        return {"experiments": results}
    except Exception as e:
        print(f"Ошибка чтения MLflow: {e}")
        return {"experiments": []}