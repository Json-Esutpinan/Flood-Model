from fastapi import APIRouter, UploadFile, File
from controller.flood_ml_controller import classify_from_upload

router = APIRouter(prefix="/model", tags=["inference"])

@router.post("/classify-image")
async def classify_image(image: UploadFile = File(...)):
    result = await classify_from_upload(image)
    return {"prediction": result}