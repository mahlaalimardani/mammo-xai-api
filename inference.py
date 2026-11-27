
import os
import pickle
import threading

import cv2
import numpy as np
import pandas as pd
import torch

from .gradcam import GradCAMPlusPlus, overlay_heatmap
from .models import MultimodalClassifier, UNet

IMG_SIZE = 224
CLINICAL_COLUMNS = ["breast_density", "image_view", "mass_shape", "mass_margins", "assessment"]
CATEGORICAL_COLUMNS = ["breast_density", "image_view", "mass_shape", "mass_margins"]
DEFAULT_THRESHOLD = 0.34  # F2-optimal threshold, chosen on the validation set in the thesis

IMAGENET_MEAN = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
IMAGENET_STD = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)


class InvalidClinicalValue(ValueError):
    """A clinical value the encoder never saw during training."""

    def __init__(self, column, value, allowed):
        self.column, self.value, self.allowed = column, value, allowed
        super().__init__(f"{column}={value!r} is not a known value. Allowed: {allowed}")


class Predictor:
    """Loads the models once at start-up and serves predictions."""

    def __init__(self, weights_dir: str, threshold: float = DEFAULT_THRESHOLD, device: str = "cpu"):
        self.device = torch.device(device)
        self.threshold = threshold
        self._clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))

        with open(os.path.join(weights_dir, "clinical_encoder.pkl"), "rb") as f:
            self.encoder = pickle.load(f)
        clinical_dim = sum(len(c) for c in self.encoder.categories_)

        self.unet = UNet().to(self.device)
        self.unet.load_state_dict(self._load(os.path.join(weights_dir, "unet_best.pt")))
        self.unet.eval()

        self.classifier = MultimodalClassifier(clinical_dim).to(self.device)
        self.classifier.load_state_dict(self._load(os.path.join(weights_dir, "classifier_best.pt")))
        self.classifier.eval()

        self.gradcam = GradCAMPlusPlus(self.classifier, self.classifier.gradcam_target_layer)
        self._gradcam_lock = threading.Lock()  # Grad-CAM keeps state on the object

    def _load(self, path):
        return torch.load(path, map_location=self.device, weights_only=False)

    #  the four pipeline steps

    def preprocess(self, image_bytes: bytes) -> torch.Tensor:
        """Same as read_image_gray in the thesis: grayscale -> resize -> CLAHE -> [0, 1]."""
        arr = np.frombuffer(image_bytes, dtype=np.uint8)
        img = cv2.imdecode(arr, cv2.IMREAD_GRAYSCALE)
        if img is None:
            raise ValueError("The uploaded file is not an image OpenCV can read.")
        img = cv2.resize(img, (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_AREA)
        img = self._clahe.apply(img)
        img = img.astype(np.float32) / 255.0
        return torch.from_numpy(img).unsqueeze(0).unsqueeze(0).to(self.device)  # (1, 1, 224, 224)

    @torch.inference_mode()
    def attention(self, img: torch.Tensor) -> torch.Tensor:
        """Same as build_attention_cache_resumable, including the uint8 rounding of the cache."""
        probs = torch.sigmoid(self.unet(img))
        attended = (img * (0.2 + 0.8 * probs)).clamp(0, 1)
        return attended.mul(255).byte().float().div(255)

    def encode_clinical(self, clinical: dict) -> torch.Tensor:
        """Same encoder the thesis fitted on the training set, with a loud check
        instead of handle_unknown='ignore' silently turning a typo into zeros."""
        row = {}
        for col, known in zip(CLINICAL_COLUMNS, self.encoder.categories_):
            row[col] = self._match_category(col, clinical[col], list(known))
        df = pd.DataFrame([row])[CLINICAL_COLUMNS]
        vec = self.encoder.transform(df).astype(np.float32)
        return torch.from_numpy(vec).to(self.device)

    @staticmethod
    def _match_category(col, value, known):
        if col in CATEGORICAL_COLUMNS:
            candidates = [str(value), str(value).upper()]
            if isinstance(value, (int, float)):
                candidates.append(str(float(value)))  # "2" vs "2.0", depending on how pandas read the CSV
        else:
            candidates = [value, float(value)]
        for c in candidates:
            if c in known:
                return c
        raise InvalidClinicalValue(col, value, [str(k) for k in known])

    def to_backbone_input(self, attended: torch.Tensor) -> torch.Tensor:
        """Same as normalize_for_backbone: 3 channels + ImageNet mean/std."""
        img_3ch = attended[0].cpu().repeat(3, 1, 1)
        return ((img_3ch - IMAGENET_MEAN) / IMAGENET_STD).unsqueeze(0).to(self.device)

    # public API

    @torch.inference_mode()
    def predict(self, image_bytes: bytes, clinical: dict) -> dict:
        clinical_vec = self.encode_clinical(clinical)
        attended = self.attention(self.preprocess(image_bytes))
        logit = self.classifier(self.to_backbone_input(attended), clinical_vec)
        prob = torch.sigmoid(logit).item()
        return {
            "prob_malignant": round(prob, 4),
            "label": "malignant" if prob > self.threshold else "benign",
            "threshold": self.threshold,
        }

    def explain(self, image_bytes: bytes, clinical: dict) -> np.ndarray:
        """Grad-CAM++ overlay (BGR uint8). No inference_mode here: Grad-CAM needs gradients."""
        clinical_vec = self.encode_clinical(clinical)
        attended = self.attention(self.preprocess(image_bytes))
        inp = self.to_backbone_input(attended).clone()
        with self._gradcam_lock:
            cam = self.gradcam.generate(inp, clinical_vec)
        return overlay_heatmap(attended[0, 0].cpu().numpy(), cam)
