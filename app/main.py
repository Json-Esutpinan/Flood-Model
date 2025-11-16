from fastapi import FastAPI
from app.api.routes import router

app = FastAPI(
    title="Flood-Image Detection API",
    version="1.0.0",
    description="Servicio de inferencia para clasificación de inundaciones"
)

app.include_router(router)

@app.get("/healthz")
async def healthz():
    return {"status": "ok"}
