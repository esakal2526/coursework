# explain/gradcam.py
import sys
import os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import torch
import torch.nn.functional as F
import numpy as np
import cv2


class GradCAM:
    def __init__(self, model, target_layer):
        """
        model: PyTorch model
        target_layer: последний сверточный слой (model.last_conv)
        """
        self.model = model
        self.target_layer = target_layer
        self.gradients = None
        self.activations = None
        self._register_hooks()

    def _register_hooks(self):
        def forward_hook(module, input, output):
            self.activations = output.detach()

        def backward_hook(module, grad_input, grad_output):
            self.gradients = grad_output[0].detach()

        self.target_layer.register_forward_hook(forward_hook)
        self.target_layer.register_backward_hook(backward_hook)

    def generate(self, image, class_idx=None):
        """
        image: Tensor [1, C, H, W]
        class_idx: целевой класс (если None — берется предсказанный)
        """
        self.model.zero_grad()
        logits = self.model(image)

        if class_idx is None:
            class_idx = logits.argmax(dim=1).item()

        score = logits[:, class_idx]
        score.backward()

        # Grad-CAM
        gradients = self.gradients        # [B, C, H, W]
        activations = self.activations    # [B, C, H, W]

        weights = gradients.mean(dim=(2, 3), keepdim=True)
        cam = (weights * activations).sum(dim=1, keepdim=True)
        cam = F.relu(cam)

        cam = cam.squeeze().cpu().numpy()
        cam -= cam.min()
        cam /= (cam.max() + 1e-8)

        return cam

    @staticmethod
    def overlay(cam, image):
        """
        cam: [H, W]
        image: Tensor [C, H, W]
        """
        cam = cv2.resize(cam, (image.shape[2], image.shape[1]))
        heatmap = cv2.applyColorMap(np.uint8(255 * cam), cv2.COLORMAP_JET)
        heatmap = np.float32(heatmap) / 255

        img = image.permute(1, 2, 0).cpu().numpy()
        if img.shape[2] == 1:
            img = np.repeat(img, 3, axis=2)

        overlay = heatmap + img
        overlay /= overlay.max()

        return overlay