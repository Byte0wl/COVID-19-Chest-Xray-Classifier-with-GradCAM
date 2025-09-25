from typing import Optional
import torch
import torch.nn.functional as F

class GradCAM:
    """
    Lightweight Grad-CAM for convolutional backbones (ResNet/DenseNet).

    Usage:
        model, target_layer = build_model(...)
        cam = GradCAM(model, target_layer)
        logits = model(x)                      # x: [B,3,224,224]
        heat = cam(logits, class_idx=top_idx)  # -> [B,1,H,W] in 0..1
    """
    def __init__(self, model: torch.nn.Module, target_layer: torch.nn.Module):
        self.model = model
        self.target_layer = target_layer
        self.activations = None
        self.gradients = None

        # Save forward activations and backward gradients from the target conv layer
        self._fwd_hook = target_layer.register_forward_hook(self._hook_activations)
        # full_backward_hook works for both nn.Module and scripted modules
        self._bwd_hook = target_layer.register_full_backward_hook(self._hook_gradients)

    def _hook_activations(self, module, inputs, output):
        # output shape: [B, C, H, W]
        self.activations = output.detach()

    def _hook_gradients(self, module, grad_input, grad_output):
        # grad_output[0] shape: [B, C, H, W]
        self.gradients = grad_output[0].detach()

    def remove_hooks(self):
        try:
            self._fwd_hook.remove()
        except Exception:
            pass
        try:
            self._bwd_hook.remove()
        except Exception:
            pass

    def __call__(self, logits: torch.Tensor, class_idx: Optional[int] = None) -> torch.Tensor:
        """
        Compute Grad-CAM heatmap.

        Args:
            logits: [B, num_classes] (raw, before sigmoid/softmax)
            class_idx: int or None. If None, uses argmax per sample.

        Returns:
            cam: [B, 1, H, W] normalized to 0..1
        """
        if logits.ndim != 2:
            raise ValueError("Expected logits shape [B, num_classes].")

        B = logits.size(0)
        if class_idx is None:
            target_indices = torch.argmax(logits, dim=1)
        else:
            target_indices = torch.tensor([class_idx] * B, device=logits.device, dtype=torch.long)

        # Sum the scores of the target classes for all batch elements
        scores = logits.gather(1, target_indices.view(-1, 1)).sum()

        # Backprop to get gradients at target layer
        self.model.zero_grad(set_to_none=True)
        scores.backward(retain_graph=True)

        # activations/gradients: [B, C, H, W]
        A = self.activations
        G = self.gradients
        if A is None or G is None:
            raise RuntimeError("Hooks did not capture activations/gradients. Ensure target_layer is correct.")

        # Channel weights: global-average pooled gradients
        weights = G.mean(dim=(2, 3), keepdim=True)  # [B, C, 1, 1]

        # Weighted sum of activations
        cam = (weights * A).sum(dim=1, keepdim=True)  # [B, 1, H, W]
        cam = F.relu(cam)

        # Normalize per-sample to 0..1
        cam_min = cam.amin(dim=(2, 3), keepdim=True)
        cam_max = cam.amax(dim=(2, 3), keepdim=True)
        cam = (cam - cam_min) / (cam_max - cam_min + 1e-6)

        return cam
