"""
ResNet-18 for Face Liveness Detection
======================================
Pretrained ImageNet backbone modified for binary classification.

Label Convention
----------------
- **Live (genuine)** = 1
- **Spoof (attack)** = 0

The final FC layer outputs a single neuron with Sigmoid activation,
producing P(live) in [0, 1].

Usage
-----
    from src.model import LivenessResNet

    model = LivenessResNet(pretrained=True)
    probs = model(batch)        # shape: (B,)  values in [0, 1]
"""

import torch
import torch.nn as nn
from torchvision import models


class LivenessResNet(nn.Module):
    """ResNet-18 adapted for binary face liveness detection.

    Parameters
    ----------
    pretrained : bool
        If ``True``, loads ImageNet-pretrained weights and fine-tunes.
    dropout : float
        Dropout probability before the final linear layer.
    """

    def __init__(self, pretrained: bool = True, dropout: float = 0.5):
        super().__init__()

        # ── Backbone ──────────────────────────────────────────────
        weights = models.ResNet18_Weights.DEFAULT if pretrained else None
        self.backbone = models.resnet18(weights=weights)

        in_features = self.backbone.fc.in_features  # 512 for ResNet-18

        # ── Classifier head: 512 → 1 + Sigmoid ───────────────────
        self.backbone.fc = nn.Sequential(
            nn.Dropout(p=dropout),
            nn.Linear(in_features, 1),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass.

        Parameters
        ----------
        x : torch.Tensor
            Input images, shape ``(B, 3, 224, 224)``.

        Returns
        -------
        torch.Tensor
            Predicted P(live) for each sample, shape ``(B,)``.
        """
        return self.backbone(x).squeeze(-1)

    def freeze_backbone(self) -> None:
        """Freeze all backbone layers except the classifier head.
        Useful for initial fine-tuning epochs.
        """
        for name, param in self.backbone.named_parameters():
            if "fc" not in name:
                param.requires_grad = False

    def unfreeze_backbone(self) -> None:
        """Unfreeze all parameters for end-to-end training."""
        for param in self.backbone.parameters():
            param.requires_grad = True

    def count_parameters(self) -> dict[str, int]:
        """Return trainable / total parameter counts."""
        total = sum(p.numel() for p in self.parameters())
        trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
        return {"total": total, "trainable": trainable, "frozen": total - trainable}


# ── Quick sanity check ────────────────────────────────────────────────
if __name__ == "__main__":
    model = LivenessResNet(pretrained=False)
    dummy = torch.randn(2, 3, 224, 224)
    out = model(dummy)
    print(f"Input:  {dummy.shape}")
    print(f"Output: {out.shape}  values={out.detach().tolist()}")
    print(f"Params: {model.count_parameters()}")
