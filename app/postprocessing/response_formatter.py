import torch

class ResponseFormatter:
    """Handles confidence score calculation and response formatting"""
    
    def __init__(self):
        self.id2label = {
            "0": "flooded",
            "1": "non_flooded"
        }
    
    def format_response(self, logits) -> dict:
        """
        Converts model logits to confidence scores with labels
        
        Args:
            logits: Raw model output logits
            
        Returns:
            Dictionary mapping class labels to confidence scores
        """
        probs = torch.nn.functional.softmax(torch.tensor(logits), dim=1).squeeze().tolist()
        return {self.id2label[str(i)]: round(probs[i], 3) for i in range(len(probs))}
