import os
import gc
import pickle
import numpy as np
import pandas as pd
import lightgbm as lgb
import mlflow

# Импорты из твоих модулей (предполагаем, что ты их уже разнес)
from app.pipeline.features import CandidateGenerator, ConstantFeatureGenerator, DynamicFeatureGenerator
from app.pipeline.data_prep import DataOrchestrator
from app.pipeline.utils import reduce_memory_usage

class ModelTrainer:
    def __init__(self, data_dir: str, models_dir: str = "models"):
        self.data_dir = data_dir
        self.models_dir = models_dir
        os.makedirs(self.models_dir, exist_ok=True)

    def _load_data(self) -> dict:
        """Загружает последнюю версию данных из директории (например, data/app_storage/current)"""
        print(f"Загрузка данных из {self.data_dir}...")
        data = {}
        files = {
            'people': 'people.csv', 
            'segments': 'segments.csv',
            'transaction': 'transaction.csv', 
            'offer': 'offer.csv',
            'merchant': 'merchant.csv', 
            'offer_seens': 'offer_seens.csv',
            'offer_activation': 'offer_activation.csv', 
            'offer_reward': 'offer_reward.csv',
            'receipts': 'receipts.csv', 
            'financial_account': 'financial_account.csv'
        }
        for key, filename in files.items():
            path = os.path.join(self.data_dir, filename)
            if os.path.exists(path):
                data[key] = pd.read_csv(path)
            else:
                data[key] = pd.DataFrame()
        return data

    def train(self, version: str):
        data = self._load_data()
        
        # УРЕЗАННЫЕ ПАРАМЕТРЫ ДЛЯ СКОРОСТИ И ЭКОНОМИИ ПАМЯТИ
        cand_gen = CandidateGenerator(
            als_factors=16,       # Было 64
            als_iter=10,          # Было 20
            max_candidates=10000, # Урезали пул
            train_negatives=2000  # Меньше негативов на обучение
        )
        const_gen = ConstantFeatureGenerator()
        dyn_gen = DynamicFeatureGenerator()
        orchestrator = DataOrchestrator(cand_gen, const_gen, dyn_gen)

        print("[Trainer] Запуск сборки датасета (без валидации)...")
        # Отключаем валидацию, получаем только train_df
        train_df, _, _ = orchestrator.run_pipeline(data, use_validation=False)
        train_df = reduce_memory_usage(train_df)
        gc.collect()

        print("[Trainer] Кодирование категорий...")
        cat_cols_to_use = []
        category_encoders_dict = {}

        for col in train_df.columns:
            if col in ['user_id', 'offer_id', 'target', 'brand_dk']:
                continue
            
            col_type = train_df[col].dtype
            if col_type == 'object' or col_type.name == 'string' or col in ['gender_cd', 'region', 'segment']:
                train_df[col] = train_df[col].astype(object).fillna('Unknown').astype(str).replace('nan', 'Unknown')
                # -------------------------
                unique_vals = list(train_df[col].unique())
                
                # 0 резервируем под неизвестные (OOD) при инференсе
                val_map = {val: i + 1 for i, val in enumerate(unique_vals)}
                category_encoders_dict[col] = val_map 
                train_df[col] = train_df[col].map(val_map).fillna(0).astype(np.int32)
                cat_cols_to_use.append(col)

        # Сохраняем энкодеры для API
        with open(os.path.join(self.models_dir, 'category_encoders.pkl'), 'wb') as f:
            pickle.dump(category_encoders_dict, f)

        y_train = train_df['target'].astype(np.int8).values
        features = [c for c in train_df.columns if c not in ['user_id', 'offer_id', 'target', 'brand_dk']]
        
        lgb_train = lgb.Dataset(train_df[features], label=y_train, categorical_feature=cat_cols_to_use)

        # УРЕЗАННЫЕ ПАРАМЕТРЫ LIGHTGBM
        lgb_params = {
            'objective': 'binary',
            'metric': 'auc',
            'learning_rate': 0.1,    # Чуть быстрее шаг
            'num_leaves': 15,        # Сильно урезали деревья
            'max_depth': 4,
            'is_unbalance': True,
            'seed': 42,
            'verbose': -1,
            'n_jobs': 4              # Ограничение из задачи
        }

        print("[Trainer] Обучение модели...")
        with mlflow.start_run(run_name=f"train_{version}"):
            mlflow.log_params(lgb_params)
            mlflow.log_param("data_version", version)
            
            model = lgb.train(
                lgb_params, 
                lgb_train, 
                num_boost_round=100  # Быстрое обучение (было 500)
            )
            
            model_path = os.path.join(self.models_dir, 'lgbm_ranker.txt')
            model.save_model(model_path)
            mlflow.log_artifact(model_path)
            
            print(f"[Trainer] Обучение завершено. Модель сохранена в {model_path}")

if __name__ == "__main__":
    # Для ручного запуска
    trainer = ModelTrainer(data_dir="data/app_storage/current")
    trainer.train(version="v1")