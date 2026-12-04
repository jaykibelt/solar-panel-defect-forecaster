from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image

from .model import SolarCNN

CHECKPOINT_PATH = Path(__file__).resolve().parent / "models" / "solar_cnn_binary_best.pt"
TARGET_SIZE = (24, 40)  # (width, height) for PIL resize -> tensor [1, 1, 40, 24]
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _load_checkpoint_artifacts(
    checkpoint_path: Path = CHECKPOINT_PATH,
) -> tuple[SolarCNN, dict[str, int], float]:
    """Load the trained SolarCNN weights and inference metadata from checkpoint."""
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"Checkpoint file not found: {checkpoint_path}")

    checkpoint = torch.load(checkpoint_path, map_location=DEVICE, weights_only=True)
    class_to_idx: dict[str, int] = dict(checkpoint["class_to_idx"])
    decision_threshold: float = float(checkpoint["decision_threshold"])

    model = SolarCNN(num_classes=len(class_to_idx))
    model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    model.to(DEVICE)
    model.eval()
    return model, class_to_idx, decision_threshold


model, class_to_idx, decision_threshold = _load_checkpoint_artifacts()
_DEFECT_IDX = class_to_idx["Defect"]
_NO_ANOMALY_IDX = class_to_idx["No-Anomaly"]


def preprocess_image(image: Image.Image) -> torch.Tensor:
    """Convert a PIL image to a normalized grayscale tensor of shape [1, 1, 40, 24]."""
    if not isinstance(image, Image.Image):
        raise TypeError("Expected a PIL.Image.Image instance.")

    grayscale_image = image.convert("L")
    resized_image = grayscale_image.resize(TARGET_SIZE, resample=Image.Resampling.BILINEAR)
    image_array = np.array(resized_image, dtype=np.float32, copy=True) / 255.0
    return torch.from_numpy(image_array).unsqueeze(0).unsqueeze(0)


@torch.inference_mode()
def predict_image(image: Image.Image) -> dict[str, Any]:
    """Run binary defect inference on a PIL image and return class probabilities."""
    input_tensor = preprocess_image(image).to(DEVICE)
    logits = model(input_tensor)
    probabilities = torch.softmax(logits, dim=1)[0]

    defect_probability = float(probabilities[_DEFECT_IDX].item())
    no_anomaly_probability = float(probabilities[_NO_ANOMALY_IDX].item())
    predicted_class = "Defect" if defect_probability >= decision_threshold else "No-Anomaly"

    return {
        "predicted_class": predicted_class,
        "defect_probability": defect_probability,
        "no_anomaly_probability": no_anomaly_probability,
        "threshold": decision_threshold,
    }
