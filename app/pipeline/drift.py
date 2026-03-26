import os
import pandas as pd
import warnings

# Новые импорты для Evidently 0.7.0+
try:
    from evidently import Report
    from evidently.presets import DataDriftPreset
except ImportError:
    Report = None
    DataDriftPreset = None

warnings.filterwarnings('ignore')

class DriftDetector:
    def __init__(self, storage_dir: str = "data/app_storage"):
        self.storage_dir = storage_dir
        self.sample_size = 10000 

    def _load_table(self, version: str, table_name: str) -> pd.DataFrame:
        path = os.path.join(self.storage_dir, version, f"{table_name}.csv")
        if os.path.exists(path):
            return pd.read_csv(path)
        return pd.DataFrame()

    def detect(self, old_version: str, new_version: str) -> dict:
        if old_version == "none" or not old_version:
            return {"drift_detected": True, "drift_score": 1.0, "reason": "First run"}

        if Report is None:
            return {"drift_detected": False, "drift_score": 0.0, "reason": "Evidently import failed"}

        print(f"[DriftDetector] Сравнение версий {old_version} и {new_version}...")

        tx_old = self._load_table(old_version, "transaction")
        tx_new = self._load_table(new_version, "transaction")
        seg_old = self._load_table(old_version, "segments")
        seg_new = self._load_table(new_version, "segments")

        if tx_old.empty or tx_new.empty:
            return {"drift_detected": False, "drift_score": 0.0, "reason": "Missing tx data"}

        if not seg_old.empty and 'user_id' in tx_old.columns:
            tx_old = tx_old.merge(seg_old, on='user_id', how='left')
        if not seg_new.empty and 'user_id' in tx_new.columns:
            tx_new = tx_new.merge(seg_new, on='user_id', how='left')

        cols_to_use = ['amount_bucket', 'brand_dk', 'merchant_id_tx', 'segment']
        cols_to_use = [c for c in cols_to_use if c in tx_old.columns and c in tx_new.columns]

        df_old = tx_old[cols_to_use].copy().fillna('Unknown')
        df_new = tx_new[cols_to_use].copy().fillna('Unknown')

        if len(df_old) > self.sample_size:
            df_old = df_old.sample(n=self.sample_size, random_state=42)
        if len(df_new) > self.sample_size:
            df_new = df_new.sample(n=self.sample_size, random_state=42)

        print("[DriftDetector] Запуск Evidently Report...")
        
        try:
            # В версии 0.7+ поменялся синтаксис: пресет передается списком
            drift_report = Report([DataDriftPreset()])
            
            # В версии 0.7+ сначала передаются новые данные (current), затем старые (reference)
            drift_report.run(df_new, df_old)
            report_dict = drift_report.as_dict()
            
            # Безопасное извлечение, так как словарь тоже мог измениться
            try:
                metrics = report_dict["metrics"][0]["result"]
                dataset_drift = metrics["dataset_drift"]
                share_of_drifted_columns = metrics["share_of_drifted_columns"]
            except KeyError:
                print("[DriftDetector] Изменилась структура словаря. Используем фолбек.")
                dataset_drift = str(report_dict).find("'dataset_drift': True") != -1
                share_of_drifted_columns = 0.5 if dataset_drift else 0.0

            return {
                "drift_detected": bool(dataset_drift),
                "drift_score": round(share_of_drifted_columns, 4),
                "reason": f"Evidently drift: {dataset_drift}. Columns: {share_of_drifted_columns*100:.1f}%"
            }
        except Exception as e:
            print(f"[DriftDetector] Ошибка во время работы Evidently: {e}")
            return {"drift_detected": False, "drift_score": 0.0, "reason": f"Evidently error: {e}"}