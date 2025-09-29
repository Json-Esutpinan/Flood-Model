from transformers import AutoImageProcessor, SiglipForImageClassification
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
    return { id2label[str(i)]: round(probs[i], 3) for i in range(len(probs)) }