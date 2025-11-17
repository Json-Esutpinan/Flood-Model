import os
import onnxruntime as ort

class FloodMLModel:
    """ONNX model inference - focused only on running inference"""
    
    def __init__(self, model_path: str):
        self.ort_session = ort.InferenceSession(model_path)
    
    def predict(self, preprocessed_tensor) -> list:
        """
        Runs inference on preprocessed tensor
        
        Args:
            preprocessed_tensor: Preprocessed image tensor [1, 3, 224, 224]
            
        Returns:
            Raw logits from the model
        """
        ort_inputs = {"pixel_values": preprocessed_tensor}
        ort_outs = self.ort_session.run(None, ort_inputs)
        return ort_outs[0]


# Singleton instance
_model_instance = None

def get_model_instance():
    """Returns singleton model instance"""
    global _model_instance
    if _model_instance is None:
        # Use relative path from project root
        model_path = os.path.join(os.path.dirname(__file__), "..", "siglip_flood.onnx")
        model_path = os.path.abspath(model_path)
        _model_instance = FloodMLModel(model_path)
    return _model_instance