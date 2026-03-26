import numpy as np
import pandas as pd 
import time
from contextlib import contextmanager

@contextmanager
def timer(name):
    t0 = time.time()
    yield
    print(f"[{name}] выполнено за {time.time() - t0:.3f} сек")


def calculate_custom_map_at_k(df: pd.DataFrame, k: int = 100) -> float:
    """Честный MAP@K, учитывающий только покупки (target == 1)."""
    aps = []
    for offer_id, group in df.groupby('offer_id'):
        sorted_group = group.sort_values(by='score', ascending=False).head(k)
        hits = 0
        sum_precisions = 0.0
        actual_purchasers = len(group[group['target'] == 1])
        
        if actual_purchasers == 0:
            continue
            
        total_actual_positives = min(actual_purchasers, k)
        for i, (index, row) in enumerate(sorted_group.iterrows()):
            if row['target'] == 1: 
                hits += 1
                sum_precisions += hits / (i + 1.0)
                
        aps.append(sum_precisions / total_actual_positives)
    return np.mean(aps) if aps else 0.0
def reduce_memory_usage(df):
    """Сжимает датафрейм in-place без создания копий"""
    if df is None or df.empty: return df
    
    for col in df.columns:
        col_type = df[col].dtype
        
        # Булевы -> int8 (1 байт)
        if col_type == 'bool':
            df[col] = df[col].astype(np.int8)
            
        # Сжатие float64 -> float32
        elif str(col_type).startswith('float'):
            df[col] = df[col].astype(np.float32)
            
        # Сжатие int64 -> int8/16/32
        elif str(col_type).startswith('int'):
            c_min = df[col].min()
            c_max = df[col].max()
            if c_min > np.iinfo(np.int8).min and c_max < np.iinfo(np.int8).max:
                df[col] = df[col].astype(np.int8)
            elif c_min > np.iinfo(np.int16).min and c_max < np.iinfo(np.int16).max:
                df[col] = df[col].astype(np.int16)
            elif c_min > np.iinfo(np.int32).min and c_max < np.iinfo(np.int32).max:
                df[col] = df[col].astype(np.int32)
                
    return df

