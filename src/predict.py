"""
Inference pipeline for crop classification and moisture estimation.
Handles image loading, preprocessing, model inference, and result formatting.
"""

import os
import numpy as np
import torch
from PIL import Image

from src.model import MultiTaskNet
from src.utils import (
    load_config, normalize_bands, compute_ndvi, resize_image,
    get_crop_name, get_moisture_category, create_color_map,
)


class Predictor:
    """Inference engine for crop-moisture prediction."""

    def __init__(self, model_path=None, config=None, device=None):
        self.config = config or load_config()
        self.device = device or torch.device(
            "cuda" if torch.cuda.is_available() else "cpu")

        if model_path and os.path.exists(model_path):
            self.model = self._load_model(model_path)
        else:
            self.model = self._create_demo_model()

        self.model.eval()
        self.color_map = create_color_map(self.config["model"]["num_classes"])

    def _load_model(self, path):
        """Load trained model from checkpoint."""
        checkpoint = torch.load(path, map_location=self.device, weights_only=False)
        cfg = checkpoint.get("config", self.config)

        model = MultiTaskNet(
            backbone_name=cfg["model"]["backbone"],
            num_classes=cfg["model"]["num_classes"],
            in_channels=cfg["data"]["num_bands"],
            pretrained=False,
            dropout=cfg["model"]["dropout"],
        )
        model.load_state_dict(checkpoint["model_state_dict"])
        model.to(self.device)
        print(f"Loaded model from {path} (epoch {checkpoint.get('epoch', '?')})")
        return model

    def _create_demo_model(self):
        """Create untrained model for demo purposes."""
        cfg = self.config
        model = MultiTaskNet(
            backbone_name=cfg["model"]["backbone"],
            num_classes=cfg["model"]["num_classes"],
            in_channels=cfg["data"]["num_bands"],
            pretrained=cfg["model"]["pretrained"],
            dropout=cfg["model"]["dropout"],
        )
        model.to(self.device)
        return model

    def predict(self, image_input):
        """
        Run prediction on an image.

        Args:
            image_input: numpy array [C,H,W], file path, or PIL Image

        Returns:
            dict with crop_class, crop_name, moisture, confidence, etc.
        """
        image_tensor = self._preprocess(image_input)

        with torch.no_grad():
            logits, moisture = self.model(image_tensor)
            probs = torch.softmax(logits, dim=1)
            confidence, crop_id = probs.max(dim=1)

        crop_id = crop_id.item()
        confidence = confidence.item()
        moisture_val = moisture.item()

        return {
            "crop_class": crop_id,
            "crop_name": get_crop_name(crop_id),
            "confidence": confidence,
            "moisture_value": moisture_val,
            "moisture_category": get_moisture_category(moisture_val),
            "class_probabilities": probs.cpu().numpy().flatten().tolist(),
        }

    def predict_batch(self, images):
        """Run prediction on a batch of images."""
        results = []
        for img in images:
            results.append(self.predict(img))
        return results

    def _preprocess(self, image_input):
        """Preprocess image for model input."""
        target_size = self.config["data"]["image_size"]
        num_bands = self.config["data"]["num_bands"]

        if isinstance(image_input, str):
            image = self._load_image_file(image_input, num_bands)
        elif isinstance(image_input, Image.Image):
            image = self._pil_to_array(image_input, num_bands)
        elif isinstance(image_input, np.ndarray):
            image = image_input.copy()
        else:
            raise ValueError(f"Unsupported image input type: {type(image_input)}")

        # Ensure CHW
        if image.ndim == 2:
            image = image[np.newaxis, ...]
        elif image.ndim == 3 and image.shape[2] in [3, 4]:
            image = image.transpose(2, 0, 1)

        # Adjust channels
        if image.shape[0] < num_bands:
            # Pad with zeros or duplicate last band
            pad = np.zeros((num_bands - image.shape[0], image.shape[1], image.shape[2]),
                           dtype=np.float32)
            image = np.concatenate([image, pad], axis=0)
        elif image.shape[0] > num_bands:
            image = image[:num_bands]

        # Resize
        if image.shape[1] != target_size or image.shape[2] != target_size:
            image = resize_image(image, target_size)

        # Normalize
        image = normalize_bands(image, method="minmax")

        tensor = torch.from_numpy(image).float().unsqueeze(0).to(self.device)
        return tensor

    def _load_image_file(self, path, num_bands):
        """Load image from file path."""
        if path.endswith(('.tif', '.tiff')):
            try:
                import rasterio
                with rasterio.open(path) as src:
                    return src.read().astype(np.float32)
            except ImportError:
                pass

        if path.endswith('.npy'):
            return np.load(path).astype(np.float32)

        img = Image.open(path).convert("RGB")
        return np.array(img, dtype=np.float32).transpose(2, 0, 1)

    def _pil_to_array(self, pil_image, num_bands):
        """Convert PIL Image to numpy array."""
        if pil_image.mode != "RGB":
            pil_image = pil_image.convert("RGB")
        return np.array(pil_image, dtype=np.float32).transpose(2, 0, 1)


def predict_image(model_path, image_path, config=None):
    """Convenience function for single-image prediction."""
    predictor = Predictor(model_path=model_path, config=config)
    return predictor.predict(image_path)
