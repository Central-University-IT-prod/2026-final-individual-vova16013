import os
import glob
import json
import shutil
import pandas as pd
import traceback
from datetime import datetime
import subprocess 
from app.state import app_state
from app.pipeline.drift import DriftDetector
# Импортируем наш трейнер
from app.pipeline.trainer import ModelTrainer

INCOMING_DIR = "data/app_storage/incoming"
VERSIONS_DIR = "data/app_storage" # Здесь будут лежать папки v1, v2...
CURRENT_DIR = "data/app_storage/current" # Симлинк или копия последней валидной версии

class DataValidator:
    """Базовая замена Great Expectations для хакатона (5 содержательных проверок)"""
    def validate(self, version_dir: str) -> dict:
        checks_passed = 0
        failed_checks = []
        
        tx_path = os.path.join(version_dir, "transaction.csv")
        people_path = os.path.join(version_dir, "people.csv")
        
        if not os.path.exists(tx_path) or not os.path.exists(people_path):
            return {"valid": False, "checks_total": 5, "checks_passed": 0, "failed_checks": [{"table": "all", "check": "files_exist", "details": "Missing core tables"}]}
            
        tx_df = pd.read_csv(tx_path)
        people_df = pd.read_csv(people_path)

        # 1. Проверка на Null в user_id (transaction)
        if tx_df['user_id'].isnull().any():
            failed_checks.append({"table": "transaction", "check": "user_id_not_null", "details": "Found nulls in user_id"})
        else: checks_passed += 1

        # 2. Ссылочная целостность (все user_id из транзакций есть в people)
        tx_users = set(tx_df['user_id'].dropna())
        people_users = set(people_df['user_id'].dropna())
        if not tx_users.issubset(people_users):
            diff = len(tx_users - people_users)
            failed_checks.append({"table": "transaction", "check": "fk_user_id", "details": f"{diff} users in tx not in people"})
        else: checks_passed += 1

        # 3. Проверка merchant_id_tx
        if 'merchant_id_tx' in tx_df.columns and tx_df['merchant_id_tx'].isnull().any():
            failed_checks.append({"table": "transaction", "check": "merchant_not_null", "details": "Nulls in merchant_id_tx"})
        else: checks_passed += 1

        # 4. Проверка полноты amount_bucket
        if 'amount_bucket' in tx_df.columns and tx_df['amount_bucket'].isnull().sum() > len(tx_df) * 0.1: # Не более 10% пропусков
             failed_checks.append({"table": "transaction", "check": "amount_bucket_completeness", "details": "Too many nulls in amount"})
        else: checks_passed += 1
        
        # 5. Проверка дубликатов в справочнике people
        if people_df['user_id'].duplicated().any():
             failed_checks.append({"table": "people", "check": "unique_user_id", "details": "Duplicate user_ids found"})
        else: checks_passed += 1

        return {
            "valid": checks_passed == 5,
            "checks_total": 5,
            "checks_passed": checks_passed,
            "checks_failed": 5 - checks_passed,
            "failed_checks": failed_checks
        }


def assemble_batches(version: str) -> str:
    """Склеивает JSON батчи в единые CSV файлы (оптимизировано по памяти)"""
    version_in_dir = os.path.join(INCOMING_DIR, version)
    version_out_dir = os.path.join(VERSIONS_DIR, version)
    os.makedirs(version_out_dir, exist_ok=True)

    valid_tables = [
        "people", "segments", "transaction", "offer", "merchant", 
        "financial_account", "offer_seens", "offer_activation", "offer_reward", "receipts"
    ]

    all_files = glob.glob(os.path.join(version_in_dir, "*.json"))

    for table in valid_tables:
        table_files = []
        for f in all_files:
            basename = os.path.basename(f) # например: "offer_seens_1.json"
            name_without_ext = basename.replace(".json", "")
            # Дробим строку с конца по последнему подчеркиванию
            parts = name_without_ext.rsplit('_', 1)
            
            # Строгая проверка: имя таблицы должно совпадать точно!
            if len(parts) == 2 and parts[0] == table and parts[1].isdigit():
                table_files.append(f)
        
        if not table_files:
            continue
            
        print(f"[Orchestrator] Сборка таблицы {table} ({len(table_files)} батчей)...")
        
        csv_path = os.path.join(version_out_dir, f"{table}.csv")
        first_batch = True
        
        for f in table_files:
            try:
                with open(f, 'r', encoding='utf-8') as file:
                    batch_data = json.load(file)
                    if batch_data:
                        df = pd.DataFrame(batch_data)
                        # Пишем на диск кусками прямо в CSV (mode='a'), экономя RAM
                        df.to_csv(csv_path, mode='w' if first_batch else 'a', header=first_batch, index=False)
                        first_batch = False
            except Exception as e:
                print(f"Ошибка обработки батча {f}: {e}")
                
    return version_out_dir
def run_pipeline_background(version: str):
    app_state.update_status(pipeline_status="running")
    print(f"[{datetime.now()}] [Orchestrator] Начат процессинг версии {version}")
    
    try:
        # 1. Сборка данных
        version_dir = assemble_batches(version)
        print(f"[Orchestrator] Батчи склеены в {version_dir}")

        # 2. Валидация
        validator = DataValidator()
        quality_report = validator.validate(version_dir)
        quality_report["version"] = version
        
        # Сохраняем стейт валидации, чтобы его могла отдать ручка /monitoring/data-quality
        app_state.last_quality_report = quality_report 

        if not quality_report["valid"]:
            print(f"[Orchestrator] Версия {version} не прошла валидацию. Пропуск обучения.")
            app_state.last_drift_report = {
                "drift_detected": False, "drift_score": 0.0, "action_taken": "skipped"
            }
            app_state.update_status(pipeline_status="idle")
            return

        # 3. Проверка дрейфа
        old_version = app_state.get_status()["data_version"]
        drift_detector = DriftDetector(storage_dir=VERSIONS_DIR)
        drift_result = drift_detector.detect(old_version, version)
        
        print(f"[Orchestrator] Результат дрейфа: {drift_result}")

        # 4. Копируем валидные данные в current (чтобы API всегда смотрело на свежие данные)
        os.makedirs(CURRENT_DIR, exist_ok=True)
        for f in glob.glob(os.path.join(version_dir, "*.csv")):
            shutil.copy(f, CURRENT_DIR)

        # 5. Принятие решения об обучении
        if drift_result["drift_detected"]:
            print(f"[Orchestrator] Дрейф обнаружен! Запускаем DVC пайплайн...")
            drift_result["action_taken"] = "retrained"
            
            # Сохраняем имя версии, чтобы trainer.py знал, что логировать в MLflow
            with open(os.path.join(CURRENT_DIR, "version.txt"), "w") as f:
                f.write(version)
            
            # ЗАПУСК ВОСПРОИЗВОДИМОГО ПАЙПЛАЙНА
            subprocess.run(["dvc", "repro", "train"], check=True)
            
            app_state.update_status(
                data_version=version,
                model_version=f"{version}_model",
                pipeline_status="idle",
                ready=True
            )
        else:
            print(f"[Orchestrator] Дрейфа нет. Обновляем только данные.")
            drift_result["action_taken"] = "none"
            app_state.update_status(
                data_version=version,
                pipeline_status="idle",
                ready=True
            )
        app_state.last_drift_report = drift_result

    except Exception as e:
        print(f"[Orchestrator] Ошибка в пайплайне: {e}")
        traceback.print_exc()
        app_state.update_status(pipeline_status="failed")