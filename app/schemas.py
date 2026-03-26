from pydantic import BaseModel, Field, ConfigDict # <-- Добавили ConfigDict
from typing import List, Dict, Any, Optional

# --- Запросы (Requests) ---
class BatchRequest(BaseModel):
    version: str
    table: str
    batch_id: int
    total_batches: int
    records: List[Dict[str, Any]]

class CommitRequest(BaseModel):
    version: str

class LookalikeRequest(BaseModel):
    merchant_id: int
    offer_id: int
    top_n: int = Field(..., ge=1, le=1000)

class LookalikeBatchRequest(BaseModel):
    requests: List[LookalikeRequest]

# --- Ответы (Responses) ---
class StatusResponse(BaseModel):
    model_config = ConfigDict(protected_namespaces=()) # <-- Добавили эту строку
    ready: bool
    model_version: str
    data_version: str
    pipeline_status: str # "idle" | "running" | "failed"

class Reason(BaseModel):
    feature: str
    impact: float

class AudienceMember(BaseModel):
    user_id: int
    score: float

class LookalikeResponse(BaseModel):
    model_config = ConfigDict(protected_namespaces=()) # <-- И добавили сюда
    merchant_id: int
    offer_id: int
    audience: List[AudienceMember]
    audience_size: int
    model_version: str
    reasons: List[Reason]