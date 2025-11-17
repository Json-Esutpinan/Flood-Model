import numpy as np
from PIL import Image
from torchvision import transforms

class ImagePreprocessor:
    """Handles image validation and transformation for model inference"""
    
    def __init__(self):
        self.preprocess = transforms.Compose([
            transforms.Resize((224, 224)),  # Tamaño estándar para SigLIP
            transforms.ToTensor(),          # Convierte a tensor [C,H,W]
            transforms.Normalize(           # Normalización simétrica
                mean=[0.5, 0.5, 0.5],
                std=[0.5, 0.5, 0.5]
            )
        ])
    
    def prepare_image(self, image_array: np.ndarray) -> np.ndarray:
        """
        Converts numpy array to preprocessed tensor ready for ONNX inference
        
        Args:
            image_array: RGB image as numpy array
            
        Returns:
            Preprocessed tensor as numpy array with shape [1, 3, 224, 224]
        """
        pil = Image.fromarray(image_array).convert("RGB")
        tensor = self.preprocess(pil).unsqueeze(0).numpy()
        return tensor
