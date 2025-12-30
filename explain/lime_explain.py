# explain/lime_explain.py
import sys
import os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import numpy as np
import torch
import torch.nn.functional as F
from lime import lime_image
from skimage.segmentation import slic
from skimage.color import gray2rgb


class LimeImageExplainerWrapper:
    def __init__(self, model, device):
        self.model = model
        self.device = device
        self.model.eval()
        self.explainer = lime_image.LimeImageExplainer()

    def _predict(self, images):

        images = np.array(images)


        if images.ndim == 3:
            # [H, W, C] -> [1, H, W, C]
            images = images[None, ...]

        if images.ndim == 5:
            # remove singleton dimensions safely
            images = np.squeeze(images)

            if images.ndim == 3:
                images = images[None, ...]

        if images.ndim != 4:
            raise ValueError(f"Unexpected image shape from LIME: {images.shape}")

        # images: [N, H, W, C]
        images = torch.from_numpy(images).float()
        images = images.permute(0, 3, 1, 2).to(self.device)

        # MNIST: convert RGB -> grayscale
        if images.shape[1] == 3 and self.model.features[0].in_channels == 1:
            images = images.mean(dim=1, keepdim=True)

        with torch.no_grad():
            logits = self.model(images)
            probs = F.softmax(logits, dim=1)

        return probs.cpu().numpy()

    def explain(self, image, label, num_samples=1000):
        """
        image: Tensor [C, H, W]
        label: целевой класс
        """
        img = image.permute(1, 2, 0).cpu().numpy()

        if img.shape[2] == 1:
            img = gray2rgb(img)

        explanation = self.explainer.explain_instance(
        img,
        self._predict,
        labels=(label,),
        hide_color=0.0,
        num_samples=num_samples,
        segmentation_fn=lambda x: slic(
            x,
            n_segments=10,        # меньше сегментов
            compactness=1,     
            start_label=1
        )
    )

        lime_img, mask = explanation.get_image_and_mask(
        label,
        positive_only=True,
        hide_rest=True,          # КРИТИЧНО
        num_features=5
    )

        return lime_img, mask