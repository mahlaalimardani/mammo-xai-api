
import cv2
import numpy as np
import torch
import torch.nn.functional as F


class GradCAMPlusPlus:
    def __init__(self, model, target_layer):
        self.model = model
        self.activations, self.gradients = None, None
        self._handles = [
            target_layer.register_forward_hook(self._save_activations),
            target_layer.register_full_backward_hook(self._save_gradients),
        ]

    def _save_activations(self, module, inp, out):
        self.activations = out.detach()

    def _save_gradients(self, module, grad_in, grad_out):
        self.gradients = grad_out[0].detach()

    def remove(self):
        for h in self._handles:
            h.remove()

    def generate(self, img, clinical):
        self.model.zero_grad(set_to_none=True)
        with torch.enable_grad():
            logit = self.model(img, clinical)
            logit.sum().backward()
        A, G = self.activations, self.gradients
        g2, g3 = G ** 2, G ** 3
        denom = 2 * g2 + A.sum(dim=(2, 3), keepdim=True) * g3
        denom = torch.where(denom != 0, denom, torch.ones_like(denom))
        alpha = g2 / denom
        w = (alpha * F.relu(G)).sum(dim=(2, 3), keepdim=True)
        cam = F.relu((w * A).sum(dim=1, keepdim=True))
        cam = F.interpolate(cam, size=img.shape[2:], mode="bilinear", align_corners=False)[0, 0]
        cam = cam - cam.min()
        cam = cam / (cam.max() + 1e-8)
        return cam.detach().cpu().numpy()


def overlay_heatmap(image_gray, cam, alpha=0.4):
    heatmap = cv2.applyColorMap((cam * 255).astype(np.uint8), cv2.COLORMAP_JET)
    img_rgb = cv2.cvtColor((image_gray * 255).astype(np.uint8), cv2.COLOR_GRAY2BGR)
    return cv2.addWeighted(img_rgb, 1 - alpha, heatmap, alpha, 0)
