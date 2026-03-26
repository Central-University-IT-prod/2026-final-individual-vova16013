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

import warnings


class CandidateGenerator:
    """Отбор до 30 000 кандидатов + извлечение таргетов."""
    def __init__(self, als_factors=64, als_iter=20, max_candidates=30000, train_negatives=4000):
        self.als_factors = als_factors
        self.als_iter = als_iter
        self.max_candidates = max_candidates
        self.als_model = None
        self.train_negatives = train_negatives # Лимит для LightGBM (Hard + Random)
        self.user_map = {}
        self.brand_map = {}
        self.rev_user_map = {}

    def _prep_maps(self, history_data):
        offer_brand = history_data['offer'].merge(history_data['merchant'], on='merchant_id_offer', how='inner')
        return offer_brand[['offer_id', 'brand_dk']].drop_duplicates()

    def _get_blacklisted_users(self, history_data, offer_brand_map):
        if 'transaction' not in history_data or history_data['transaction'].empty:
            return pd.DataFrame(columns=['user_id', 'offer_id'])
        tx = history_data['transaction'][['user_id', 'brand_dk']].drop_duplicates()
        return tx.merge(offer_brand_map, on='brand_dk')[['user_id', 'offer_id']]

    def _get_targets(self, target_data, offer_brand_map, blacklist):
        purchases = pd.DataFrame(columns=['user_id', 'offer_id', 'target'])
        
        if 'transaction' in target_data and not target_data['transaction'].empty:
            tx = target_data['transaction'][['user_id', 'brand_dk']].dropna()
            purchases = tx.merge(offer_brand_map, on='brand_dk')[['user_id', 'offer_id']].drop_duplicates()
            # СТАВИМ ТАРГЕТ 1 ТОЛЬКО ЗА ПОКУПКИ
            purchases['target'] = 1 

        # Клики (activations) больше не добавляем, они становятся хард-негативами!
        all_targets = purchases
        
        if not blacklist.empty:
            all_targets = all_targets.merge(blacklist, on=['user_id', 'offer_id'], how='left', indicator=True)
            all_targets = all_targets[all_targets['_merge'] == 'left_only'].drop(columns=['_merge'])
            
        return all_targets

    def _fit_weighted_als(self, history_data):
        with timer("Обучение взвешенного ALS (Клики=1, Покупки=5)"):
            interactions_list = []
            
            # Покупки из истории (вес 5)
            if 'transaction' in history_data and not history_data['transaction'].empty:
                tx = history_data['transaction'][['user_id', 'brand_dk']].dropna()
                tx['weight'] = 5
                interactions_list.append(tx)
                
            # Клики из истории (вес 1)
            if 'offer_activation' in history_data and not history_data['offer_activation'].empty:
                act = history_data['offer_activation'][['user_id', 'offer_id']].dropna()
                offer_brand = self._prep_maps(history_data)
                act = act.merge(offer_brand, on='offer_id')[['user_id', 'brand_dk']]
                act['weight'] = 1
                interactions_list.append(act)

            if not interactions_list:
                return

            inter_df = pd.concat(interactions_list).groupby(['user_id', 'brand_dk'])['weight'].sum().reset_index()
            
            users, brands = inter_df['user_id'].unique(), inter_df['brand_dk'].unique()
            self.user_map = {u: i for i, u in enumerate(users)}
            self.brand_map = {b: i for i, b in enumerate(brands)}
            self.rev_user_map = {i: u for i, u in enumerate(users)}
            
            row = inter_df['user_id'].map(self.user_map).values
            col = inter_df['brand_dk'].map(self.brand_map).values
            data = inter_df['weight'].values
            
            sparse_matrix = sp.coo_matrix((data, (row, col)), shape=(len(users), len(brands))).tocsr()
            self.als_model = implicit.als.AlternatingLeastSquares(
                factors=self.als_factors, iterations=self.als_iter, random_state=42, calculate_training_loss=False
            )
            self.als_model.fit(sparse_matrix, show_progress=False)

    def generate(self, history_data: dict, target_data: dict, mode: str) -> pd.DataFrame:
        offer_brand_map = self._prep_maps(history_data)
        blacklist = self._get_blacklisted_users(history_data, offer_brand_map)
        targets_df = self._get_targets(target_data, offer_brand_map, blacklist)
        
        # Обучаем/используем ALS только если есть хистори
        self._fit_weighted_als(history_data)
        
        all_users = history_data.get('people', pd.DataFrame({'user_id': []}))['user_id'].unique()
        if len(all_users) == 0 and self.user_map:
            all_users = list(self.user_map.keys())

        # Глобальный Fallback (самые активные юзеры), если ALS вообще не может ничего выдать
        top_active_users = []
        if 'transaction' in history_data and not history_data['transaction'].empty:
            top_active_users = history_data['transaction']['user_id'].value_counts().head(self.max_candidates).index.tolist()

        candidates_list = []
        if mode in ['train', 'val_lgb']:
            active_offers = targets_df['offer_id'].unique()  # Только офферы с таргетами!
        else:
            active_offers = offer_brand_map['offer_id'].unique()
        with timer(f"Генерация кандидатов для {mode}"):
            for offer_id in active_offers:
                brand_match = offer_brand_map[offer_brand_map['offer_id'] == offer_id]
                brand_dk = brand_match['brand_dk'].iloc[0] if not brand_match.empty else None
                
                banned_users = blacklist[blacklist['offer_id'] == offer_id]['user_id']
                available_users = pd.Series(all_users)[~pd.Series(all_users).isin(banned_users)]
                
                # 1. Позитивы (клики/покупки)
                offer_targets = targets_df[targets_df['offer_id'] == offer_id]
                if mode in ['train', 'val_lgb']:
                    max_positives = 5000 # Оставляем место под негативы
                    if len(offer_targets) > max_positives:
                        # Чтобы не терять ценный сигнал, приоритезируем покупки (target==3) над кликами (target==1)
                        offer_targets = offer_targets.sort_values('target', ascending=False).head(max_positives)
                
                pos_users = offer_targets['user_id'].tolist()
                pos_users = offer_targets['user_id'].tolist()
                
                # 2. Получаем скоры ALS (если бренд известен)
                als_cands_df = pd.DataFrame(columns=['user_id', 'score'])
                if brand_dk is not None and self.als_model and brand_dk in self.brand_map:
                    b_idx = self.brand_map[brand_dk]
                    scores = np.dot(self.als_model.user_factors, self.als_model.item_factors[b_idx])
                    temp_df = pd.DataFrame({'user_id': [self.rev_user_map[i] for i in range(len(scores))], 'score': scores})
                    als_cands_df = temp_df[temp_df['user_id'].isin(available_users)].sort_values('score', ascending=False)
                
                # 2. Формируем пул кандидатов (Без хард-негативов, чистый рандом или вся база)
                cands = []
                
                if mode in ['train', 'val_lgb']:
                    n_hard = self.train_negatives // 2
                    n_random = self.train_negatives - n_hard
                    
                    # 1. Hard Negatives (Топ ALS, но не позитивы)
                    hard_negs = als_cands_df[~als_cands_df['user_id'].isin(pos_users)].head(n_hard)['user_id'].tolist()
                    
                    # 2. Random Negatives (Рандом из оставшихся)
                    rem_users = available_users[~available_users.isin(pos_users + hard_negs)]
                    random_negs = rem_users.sample(min(len(rem_users), n_random), random_state=42).tolist()
                    
                    cands = pos_users + hard_negs + random_negs
                    
                # --- ЛОГИКА ИНФЕРЕНСА / ПОЛНОГО ЗАМЕРА (Full Base) ---
                else: 
                    # На инференсе скорим вообще всю доступную базу
                    rem_users = available_users[~available_users.isin(pos_users)]
                    cands = pos_users + rem_users.tolist()

                cand_df = pd.DataFrame({'user_id': cands, 'offer_id': offer_id, 'target': 0})
                # Убрали срез [:self.max_candidates], чтобы скорить абсолютно всю базу
                cand_df = pd.DataFrame({'user_id': cands, 'offer_id': offer_id, 'target': 0})
                # Восстанавливаем таргеты
                cand_df = pd.concat([offer_targets, cand_df]).drop_duplicates(subset=['user_id', 'offer_id'], keep='first')
                if mode in ['train', 'val_lgb']:
                    # Режем группу так, чтобы она гарантированно никогда не превысила лимит LightGBM (10 000)
                    cand_df = cand_df.head(9900)
                    
                candidates_list.append(cand_df)
                
        return pd.concat(candidates_list, ignore_index=True) if candidates_list else pd.DataFrame()


class ConstantFeatureGenerator:
    """Статика: Соцдем, Профиль Оффера/Мерчанта, Фин. счета, ALS-скор."""
    def __init__(self):
        self.als_model = None
        self.user_map = {}
        self.brand_map = {}
        self.tfidf = TfidfVectorizer(max_features=500)
        self.svd = TruncatedSVD(n_components=5, random_state=42)

    def _add_demographics(self, df, history_data):
        if 'people' in history_data:
            df = df.merge(history_data['people'], on='user_id', how='left')
        if 'segments' in history_data:
            df = df.merge(history_data['segments'], on='user_id', how='left')
        return df

    def _add_financial_accounts(self, df, history_data):
        if 'financial_account' in history_data and not history_data['financial_account'].empty:
            fa = history_data['financial_account']
            fa_agg = fa.groupby('user_id').agg(
                fa_accounts_cnt=('product_cd', 'count'),
                fa_products_nunique=('product_cd', 'nunique')
            ).reset_index()
            df = df.merge(fa_agg, on='user_id', how='left')
            df['fa_accounts_cnt'] = df['fa_accounts_cnt'].fillna(0)
            df['fa_products_nunique'] = df['fa_products_nunique'].fillna(0)
        return df

    def _add_offer_merchant_heuristics(self, df, history_data, is_train):
        if 'offer' in history_data and 'merchant' in history_data:
            # Гарантируем уникальность офферов
            offers = history_data['offer'].copy().drop_duplicates(subset=['offer_id'])
            merchants = history_data['merchant'].copy()
            
            # Эвристики дат
            offers['start_date'] = pd.to_datetime(offers['start_date'])
            offers['end_date'] = pd.to_datetime(offers['end_date'])
            offers['offer_duration_days'] = (offers['end_date'] - offers['start_date']).dt.days
            offers['offer_start_month'] = offers['start_date'].dt.month
            offers['offer_start_dow'] = offers['start_date'].dt.dayofweek
            
            # Эвристики текста
            offers['offer_text'] = offers['offer_text'].fillna('')
            offers['offer_text_len'] = offers['offer_text'].str.len()
            offers['offer_text_has_pct'] = offers['offer_text'].str.contains('%').astype(int)
            
            if is_train:
                tfidf_matrix = self.tfidf.fit_transform(offers['offer_text'])
                
                # SVD требует n_components < min(n_samples, n_features)
                n_samples, n_features = tfidf_matrix.shape
                max_comps = min(n_samples - 1, n_features - 1)
                n_comps = min(5, max_comps)
                
                if n_comps > 0:
                    self.svd = TruncatedSVD(n_components=n_comps, random_state=42)
                    svd_matrix = self.svd.fit_transform(tfidf_matrix)
                else:
                    self.svd = None # Отключаем SVD для крошечных батчей
                    svd_matrix = np.zeros((n_samples, 5))
                
                # Если компонент получилось меньше 5, добиваем матрицу нулями
                if svd_matrix.shape[1] < 5:
                    padding = np.zeros((n_samples, 5 - svd_matrix.shape[1]))
                    svd_matrix = np.hstack([svd_matrix, padding])
            else:
                tfidf_matrix = self.tfidf.transform(offers['offer_text'])
                if getattr(self, 'svd', None) is not None:
                    svd_matrix = self.svd.transform(tfidf_matrix)
                    if svd_matrix.shape[1] < 5:
                        padding = np.zeros((svd_matrix.shape[0], 5 - svd_matrix.shape[1]))
                        svd_matrix = np.hstack([svd_matrix, padding])
                else:
                    svd_matrix = np.zeros((tfidf_matrix.shape[0], 5))
            
            # Раскидываем результаты по колонкам
            for i in range(5):
                offers[f'offer_svd_{i}'] = svd_matrix[:, i]
            # Мерчант: АГРЕГИРУЕМ ДО УНИКАЛЬНОГО merchant_id_offer
            if 'transaction' in history_data:
                tx = history_data['transaction']
                merch_pop = tx.groupby('brand_dk').agg(
                    merchant_tx_cnt=('user_id', 'count'),
                    merchant_unique_buyers=('user_id', 'nunique')
                ).reset_index()
                merchants = merchants.merge(merch_pop, on='brand_dk', how='left')
                
                # 🔥 Жестко схлопываем бренды
                merchants_agg = merchants.groupby('merchant_id_offer').agg(
                   merchant_tx_cnt=('merchant_tx_cnt', 'sum'),
                   merchant_unique_buyers=('merchant_unique_buyers', 'max'),
                   brand_dk=('brand_dk', 'first')  # <-- Пробрасываем ключ для ALS!
               ).reset_index()
            else:
                merchants_agg = merchants[['merchant_id_offer']].drop_duplicates()
                
            offers = offers.merge(merchants_agg, on='merchant_id_offer', how='left')
            
            # Оставляем только нужные колонки
            drop_cols = ['merchant_id_offer', 'start_date', 'end_date', 'offer_text']
            offers = offers.drop(columns=[c for c in drop_cols if c in offers.columns])
            
            df = df.merge(offers, on='offer_id', how='left')
        return df

    def _fit_predict_als_features(self, df, history_data, is_train):
        if 'transaction' in history_data:  # <-- Обучаем векторное пространство актуальной эпохи
            tx = history_data['transaction'].dropna(subset=['brand_dk'])
            if not tx.empty:
                inter = tx.groupby(['user_id', 'brand_dk']).size().reset_index(name='count')
                users, brands = inter['user_id'].unique(), inter['brand_dk'].unique()
                self.user_map = {u: i for i, u in enumerate(users)}
                self.brand_map = {b: i for i, b in enumerate(brands)}
                
                row = inter['user_id'].map(self.user_map).values
                col = inter['brand_dk'].map(self.brand_map).values
                sparse_matrix = sp.coo_matrix((inter['count'].values, (row, col)), shape=(len(users), len(brands))).tocsr()
                
                self.als_model = implicit.als.AlternatingLeastSquares(factors=32, iterations=15, random_state=42)
                self.als_model.fit(sparse_matrix, show_progress=False)

        if self.als_model and 'brand_dk' in df.columns:
            u_idx = df['user_id'].map(self.user_map).fillna(-1).astype(int).values
            b_idx = df['brand_dk'].map(self.brand_map).fillna(-1).astype(int).values
            
            valid = (u_idx >= 0) & (b_idx >= 0)
            scores = np.zeros(len(df), dtype=np.float32)
            if valid.any():
                u_f = self.als_model.user_factors[u_idx[valid]]
                b_f = self.als_model.item_factors[b_idx[valid]]
                scores[valid] = np.sum(u_f * b_f, axis=1)
            df['als_feature_score'] = scores
        else:
            df['als_feature_score'] = 0.0
        
        df['als_feature_score'] = df.groupby('offer_id')['als_feature_score'].rank(pct=True).fillna(0)
            
        return df

    def generate(self, df: pd.DataFrame, history_data: dict, is_train: bool) -> pd.DataFrame:
        with timer("Constant Features (Статика)"):
            df = self._add_demographics(df, history_data)
            df = self._add_financial_accounts(df, history_data)
            df = self._add_offer_merchant_heuristics(df, history_data, is_train)
            df = self._fit_predict_als_features(df, history_data, is_train)
            
            # Универсальная конвертация всех строковых/object колонок в категории для LightGBM
            for c in df.columns:
                if df[c].dtype == 'object' or df[c].dtype.name == 'string':
                    # Заполняем NaN строковым значением "Unknown", чтобы LightGBM корректно создал категорию
                    df[c] = df[c].fillna('Unknown').astype('category')
        
        df = df.drop_duplicates(subset=['user_id', 'offer_id'], keep='first').reset_index(drop=True)
        return df


class DynamicFeatureGenerator:
    """Динамика: Окна 7, 30, 90, 180 дней. Recency, Funnel, Wealth."""
    def __init__(self):
        self.windows = [7,14,30]
        self.recency_fill = 10000 # Заглушка для отсутствующих событий

    def _generate_recency_and_wealth(self, df, tx_df, anchor_date):
        if tx_df is None or tx_df.empty: return df
        tx = tx_df.copy()
        tx['dt'] = pd.to_datetime(tx['event_date'])
        tx['days_ago'] = (anchor_date - tx['dt']).dt.days
        
        # Перевод amount_bucket (строка типа '50.0' или '70') в float
        tx['amount_num'] = pd.to_numeric(tx['amount_bucket'], errors='coerce').fillna(0)
        tx['is_high_amount'] = (tx['amount_num'] >= 70).astype(int)

        # Recency
        last_tx = tx.groupby('user_id')['days_ago'].min().reset_index(name='days_since_last_tx')
        
        # Окна (Wealth)
        agg_dfs = [last_tx]
        for w in self.windows:
            w_df = tx[tx['days_ago'] <= w].groupby('user_id').agg(
                avg_amount_code=( 'amount_num', 'mean'),
                hi_amount_share=( 'is_high_amount', 'mean')
            ).reset_index().rename(columns={
                'avg_amount_code': f'avg_amount_code_{w}d',
                'hi_amount_share': f'hi_amount_share_{w}d'
            })
            agg_dfs.append(w_df)

        for a in agg_dfs:
            df = df.merge(a, on='user_id', how='left')
            
        df['days_since_last_tx'] = df['days_since_last_tx'].fillna(self.recency_fill)
        return df

    def _generate_interaction_funnel(self, df, history_data, anchor_date):
        # Вспомогательная функция для агрегации событий (seen, act, rew)
        def _process_events(table_name, date_col, prefix):
            if table_name not in history_data or history_data[table_name].empty:
                return pd.DataFrame(columns=['user_id'])
            
            ev = history_data[table_name].copy()
            ev['dt'] = pd.to_datetime(ev[date_col])
            ev['days_ago'] = (anchor_date - ev['dt']).dt.days
            
            # Recency
            res = ev.groupby('user_id')['days_ago'].min().reset_index(name=f'days_since_last_{prefix}')
            
            # Счетчики по окнам
            for w in self.windows:
                cnt = ev[ev['days_ago'] <= w].groupby('user_id').size().reset_index(name=f'{prefix}_cnt_{w}d')
                res = res.merge(cnt, on='user_id', how='outer')
            return res

        seen_agg = _process_events('offer_seens', 'start_date', 'seen')
        act_agg = _process_events('offer_activation', 'activation_date', 'act')
        rew_agg = _process_events('offer_reward', 'event_date', 'rew')
        
        df = df.merge(seen_agg, on='user_id', how='left')
        df = df.merge(act_agg, on='user_id', how='left')
        df = df.merge(rew_agg, on='user_id', how='left')
        
        # Заглушки Recency
        for p in ['seen', 'act', 'rew']:
            col = f'days_since_last_{p}'
            if col in df.columns:
                df[col] = df[col].fillna(self.recency_fill)
                
        # Сложная фича CTR (act / max(seen, 1)) за 180 дней
        if 'act_cnt_180d' in df.columns and 'seen_cnt_180d' in df.columns:
            df['act_per_seen_180d'] = df['act_cnt_180d'].fillna(0) / df['seen_cnt_180d'].fillna(1).clip(lower=1)
            
        return df

    def generate(self, df: pd.DataFrame, history_data: dict, anchor_date: pd.Timestamp) -> pd.DataFrame:
        with timer("Dynamic Features (Временные окна)"):
            df = self._generate_recency_and_wealth(df, history_data.get('transaction'), anchor_date)
            df = self._generate_interaction_funnel(df, history_data, anchor_date)
            
            # Очистка NaN в счетчиках окон
            cols_to_fill = [
                c for c in df.columns 
                if c.endswith('d') 
                and not c.startswith('days') 
                and df[c].dtype.name != 'category' # Исключаем gender_cd и другие категории
            ]
            df[cols_to_fill] = df[cols_to_fill].fillna(0)
        
        df = df.drop_duplicates(subset=['user_id', 'offer_id'], keep='first').reset_index(drop=True)
        return df