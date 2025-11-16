from fastapi import APIRouter, UploadFile, File
from app.controller.flood_ml_controller import classify_from_upload

router = APIRouter(prefix="/api")

@router.post("/classify-image")
async def classify_image(image: UploadFile = File(...)):
    result = await classify_from_upload(image)
    return {"prediction": result}