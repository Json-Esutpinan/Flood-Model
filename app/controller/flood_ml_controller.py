import io
import numpy as np
from fastapi import UploadFile, HTTPException
from PIL import Image
from app.preprocessing.image_preprocessor import ImagePreprocessor
from app.model.flood_ml_model import get_model_instance
from app.postprocessing.response_formatter import ResponseFormatter

# Initialize pipeline components
preprocessor = ImagePreprocessor()
formatter = ResponseFormatter()

async def classify_from_upload(file: UploadFile):
    """
    Orchestrates the inference pipeline:
    1. Read and validate image
    2. Preprocess image
    3. Run model inference
    4. Format response
    """
    # Read uploaded file
    content = await file.read()
    try:
        pil = Image.open(io.BytesIO(content)).convert("RGB")
    except Exception:
        raise HTTPException(status_code=400, detail="Archivo no es una imagen válida")
    
    # Convert to numpy array
    image_array = np.array(pil)
    
    # Pipeline execution
    # 1. Preprocessing
    preprocessed_tensor = preprocessor.prepare_image(image_array)
    
    # 2. Model inference
    model = get_model_instance()
    logits = model.predict(preprocessed_tensor)
    
    # 3. Postprocessing
    result = formatter.format_response(logits)
    
    return result