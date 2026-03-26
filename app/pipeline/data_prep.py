from app.pipeline.utils import timer
from app.pipeline.config import PipelineConfig
import os
import time
import numpy as np
import pandas as pd
import scipy.sparse as sp
import implicit
import lightgbm as lgb
from contextlib import contextmanager
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.decomposition import TruncatedSVD
from app.pipeline.features import CandidateGenerator, ConstantFeatureGenerator, DynamicFeatureGenerator

class DataOrchestrator:
    """Жестко нарезает данные во времени для избежания ликов."""
    def __init__(self, cand_gen, const_gen, dyn_gen, config=None):
        self.config = config or PipelineConfig()
        self.cand_gen = cand_gen
        self.const_gen = const_gen
        self.dyn_gen = dyn_gen

    def _get_date_bounds(self, data: dict) -> tuple:
        max_dates, min_dates = [], []
        if 'transaction' in data and not data['transaction'].empty:
            tx_dt = pd.to_datetime(data['transaction'][self.config.TX_DATE_COL])
            max_dates.append(tx_dt.max())
            min_dates.append(tx_dt.min())
        global_max = max(max_dates) if max_dates else pd.Timestamp.now()
        global_min = min(min_dates) if min_dates else global_max - pd.Timedelta(days=30)
        return global_min, global_max

    def _slice_table(self, df: pd.DataFrame, date_col: str, min_dt: pd.Timestamp, max_dt: pd.Timestamp) -> pd.DataFrame:
        if df is None or df.empty or date_col not in df.columns:
            return pd.DataFrame()
        temp = df.copy()
        temp['dt_temp'] = pd.to_datetime(temp[date_col])
        return temp[(temp['dt_temp'] >= min_dt) & (temp['dt_temp'] <= max_dt)].drop(columns=['dt_temp'])

    def _slice_data(self, data: dict, min_history: pd.Timestamp, max_history: pd.Timestamp, 
                    min_target: pd.Timestamp, max_target: pd.Timestamp) -> tuple:
        
        history_data = {}
        target_data = {}

        # 1. Статичные таблицы отдаем в историю как есть
        for table in ['people', 'segments', 'merchant', 'offer', 'financial_account']:
            if table in data:
                history_data[table] = data[table].copy()
                target_data[table] = data[table].copy()

        # 2. Динамичные таблицы (строгий разрез: история до max_history, таргет после)
        # Обратите внимание: History не включает max_history (строго меньше)
        max_hist_exclusive = max_history - pd.Timedelta(seconds=1)
        
        dyn_tables = {
            'transaction': self.config.TX_DATE_COL,
            'offer_activation': self.config.ACT_DATE_COL,
            'offer_seens': self.config.SEEN_DATE_COL,
            'offer_reward': self.config.REW_DATE_COL,
            'receipts': self.config.REC_DATE_COL
        }
        
        for table, date_col in dyn_tables.items():
            if table in data:
                history_data[table] = self._slice_table(data[table], date_col, min_history, max_hist_exclusive)
                target_data[table] = self._slice_table(data[table], date_col, min_target, max_target)

        return history_data, target_data

    def run_pipeline(self, data: dict, use_validation: bool = True):
        global_min, global_max = self._get_date_bounds(data)
        window = pd.Timedelta(days=int((global_max - global_min).days * self.config.TARGET_WINDOW_FRACTION))
        
        # Настройка дат
        if use_validation:
            val_target_max, val_target_min = global_max, global_max - window
            train_target_max, train_target_min = val_target_min, val_target_min - window
            train_history_max, train_history_min = train_target_min, global_min
            val_history_max, val_history_min = val_target_min, val_target_min - (train_history_max - train_history_min)
        else:
            train_target_max, train_target_min = global_max, global_max - window
            train_history_max, train_history_min = train_target_min, global_min

        train_hist, train_targ = self._slice_data(data, train_history_min, train_history_max, train_target_min, train_target_max)
        print("\n[Оркестратор] Генерация Train")
        df_train = self.cand_gen.generate(train_hist, train_targ, mode='train')
        df_train = self.const_gen.generate(df_train, train_hist, is_train=True)
        df_train = self.dyn_gen.generate(df_train, train_hist, train_history_max)

        # --- СБОРКА ВАЛИДАЦИИ ---
        df_val_lgb = pd.DataFrame()
        df_val_eval = pd.DataFrame()
        
        if use_validation:
            val_hist, val_targ = self._slice_data(data, val_history_min, val_history_max, val_target_min, val_target_max)
            
            print("\n[Оркестратор] Генерация Validation для LightGBM (Early Stopping)")
            df_val_lgb = self.cand_gen.generate(val_hist, val_targ, mode='val_lgb')
            df_val_lgb = self.const_gen.generate(df_val_lgb, val_hist, is_train=False) # is_train=False чтобы не переобучать SVD
            df_val_lgb = self.dyn_gen.generate(df_val_lgb, val_hist, val_history_max)

            print("\n[Оркестратор] Генерация Validation для честного MAP@100 (Full Recall)")
            df_val_eval = self.cand_gen.generate(val_hist, val_targ, mode='val_eval')
            df_val_eval = self.const_gen.generate(df_val_eval, val_hist, is_train=False)
            df_val_eval = self.dyn_gen.generate(df_val_eval, val_hist, val_history_max)

        return df_train, df_val_lgb, df_val_eval
    
