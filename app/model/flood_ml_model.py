""" from transformers import AutoImageProcessor, SiglipForImageClassification
from PIL import Image
import torch

MODEL_NAME = "prithivMLmods/flood-image-detection"
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
processor = AutoImageProcessor.from_pretrained(MODEL_NAME, use_fast=True)
model = SiglipForImageClassification.from_pretrained(MODEL_NAME)
model.to(DEVICE).eval()

id2label = {
    "0": "Flooded",
    "1": "Non Flooded"
}

def classify_image_array(image_array):
    pil = Image.fromarray(image_array).convert("RGB")
    inputs = processor(images=pil, return_tensors="pt").to(DEVICE)
    with torch.no_grad():
        outputs = model(**inputs)
        logits = outputs.logits
        probs = torch.nn.functional.softmax(logits, dim=1).squeeze().tolist()
    return { id2label[str(i)]: round(probs[i], 3) for i in range(len(probs)) } """

from PIL import Image
import numpy as np
import torch
import onnxruntime as ort
from torchvision import transforms

preprocess = transforms.Compose([
    transforms.Resize((224, 224)),  # Tamaño estándar para SigLIP
    transforms.ToTensor(),          # Convierte a tensor [C,H,W]
    transforms.Normalize(           # Normalización simétrica
        mean=[0.5, 0.5, 0.5],
        std=[0.5, 0.5, 0.5]
    )
])

id2label = {
    "0": "flooded",
    "1": "non_flooded"
}

ort_session = ort.InferenceSession("C:\\Users\\jeiso\\OneDrive\\Code\\Flood-Model\\app\\siglip_flood.onnx")

def classify_image_array(image_array: np.ndarray) -> dict:
    pil = Image.fromarray(image_array).convert("RGB")
    tensor = preprocess(pil).unsqueeze(0).numpy()
    ort_inputs = {"pixel_values": tensor}
    ort_outs = ort_session.run(None, ort_inputs)
    logits = ort_outs[0]
    probs = torch.nn.functional.softmax(torch.tensor(logits), dim=1).squeeze().tolist()
    return {id2label[str(i)]: round(probs[i], 3) for i in range(len(probs))}