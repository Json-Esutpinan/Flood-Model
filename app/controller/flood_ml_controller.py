import io
import numpy as np
from fastapi import UploadFile, HTTPException
from PIL import Image
from app.model.flood_ml_model import classify_image_array

async def classify_from_upload(file: UploadFile):
    content = await file.read()
    try:
        pil = Image.open(io.BytesIO(content)).convert("RGB")
    except Exception:
        raise HTTPException(status_code=400, detail="Archivo no es una imagen válida")
    image_array = np.array(pil)
    return classify_image_array(image_array)