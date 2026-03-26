import os
import pickle
import numpy as np
import pandas as pd
import lightgbm as lgb

from app.pipeline.features import CandidateGenerator, ConstantFeatureGenerator, DynamicFeatureGenerator

class LookalikePredictor:
    def __init__(self, models_dir: str = "models", data_dir: str = "data/app_storage/current"):
        self.models_dir = models_dir
        self.data_dir = data_dir
        self.model = None
        self.encoders = {}
        
        # Загружаем базу данных в память (если влезет в 8 ГБ, а урезанные данные влезут)
        self.data = self._load_data()
        self._load_artifacts()
        
        # Инициализируем генераторы (без переобучения ALS, чисто для статики/динамики)
        self.const_gen = ConstantFeatureGenerator()
        self.dyn_gen = DynamicFeatureGenerator()

    def _load_artifacts(self):
        model_path = os.path.join(self.models_dir, 'lgbm_ranker.txt')
        encoder_path = os.path.join(self.models_dir, 'category_encoders.pkl')
        
        if os.path.exists(model_path) and os.path.exists(encoder_path):
            self.model = lgb.Booster(model_file=model_path)
            with open(encoder_path, 'rb') as f:
                self.encoders = pickle.load(f)
            self.features = self.model.feature_name()

    def _load_data(self) -> dict:
        # Тот же загрузчик, что и в Trainer, чтобы применять фичи к актуальной базе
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
        return data

    def predict(self, merchant_id: int, offer_id: int, top_n: int = 100) -> dict:
        if not self.model:
            raise ValueError("Модель не загружена!")

        # 1. Формируем "болванку" кандидатов (все юзеры из 'people')
        all_users = self.data.get('people', pd.DataFrame({'user_id': []}))['user_id'].unique()
        df_infer = pd.DataFrame({'user_id': all_users, 'offer_id': offer_id})
        
        # Отфильтровываем текущих клиентов мерчанта (Бизнес-требование!)
        if 'transaction' in self.data and 'merchant' in self.data:
            tx = self.data['transaction']
            merch = self.data['merchant']
            merch_brands = merch[merch['merchant_id_offer'] == merchant_id]['brand_dk'].unique()
            current_clients = tx[tx['brand_dk'].isin(merch_brands)]['user_id'].unique()
            df_infer = df_infer[~df_infer['user_id'].isin(current_clients)]

        if df_infer.empty:
            return {"audience": [], "reasons": []}

        # 2. Навешиваем фичи (anchor_date = сейчас)
        anchor_date = pd.Timestamp.now()
        df_infer = self.const_gen.generate(df_infer, self.data, is_train=False)
        df_infer = self.dyn_gen.generate(df_infer, self.data, anchor_date)

        # 3. Применяем энкодеры
        for col, val_map in self.encoders.items():
            if col in df_infer.columns:
                df_infer[col] = df_infer[col].fillna('Unknown').astype(str)
                # Если видим новую категорию, она улетит в 0 (OOD)
                df_infer[col] = df_infer[col].map(val_map).fillna(0).astype(np.int32)

        # 4. Проверяем наличие колонок для модели
        X = df_infer[self.features].fillna(0)

        # 5. Инференс
        scores = self.model.predict(X)
        df_infer['score'] = scores
        
        # Берем ТОП-N
        df_top = df_infer.sort_values('score', ascending=False).head(top_n).copy()
        
        if df_top.empty:
            return {"audience": [], "reasons": []}

        # 6. Генерируем Reasons с помощью SHAP (pred_contrib=True)
        # Это даст матрицу: (n_samples, n_features + 1), где последнее значение - bias
        X_top = df_top[self.features].fillna(0)
        shap_values = self.model.predict(X_top, pred_contrib=True)
        
        # Считаем средний SHAP по всем ТОП-кандидатам для формирования общего impact
        mean_shap = np.mean(shap_values[:, :-1], axis=0) # Исключаем bias
        
        # Выбираем ТОП-3 фичи по абсолютному модулю влияния
        top_feature_indices = np.argsort(np.abs(mean_shap))[-3:][::-1]
        
        reasons = []
        for idx in top_feature_indices:
            feat_name = self.features[idx]
            impact = float(mean_shap[idx])
            
            # Для красивого ответа в API вытягиваем реальное значение (например "segment=u_02")
            # Для упрощения сейчас просто отдаем название фичи и средний impact
            reasons.append({
                "feature": str(feat_name),
                "impact": round(impact, 4)
            })

        audience = [
            {"user_id": int(row['user_id']), "score": float(row['score'])}
            for _, row in df_top.iterrows()
        ]

        return {
            "audience": audience,
            "reasons": reasons
        }