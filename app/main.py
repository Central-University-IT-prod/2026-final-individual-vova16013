from fastapi import FastAPI
from app.api import router

app = FastAPI(title="Look-a-Like ML Service")

# Подключаем наши роуты
app.include_router(router)

if __name__ == "__main__":
    import uvicorn
    # Запуск для локальной разработки
    uvicorn.run("app.main:app", host="0.0.0.0", port=80, reload=True)