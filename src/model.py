"""
Multi-task deep learning models for crop classification and moisture estimation.
Supports ResNet and EfficientNet backbones with dual output heads.
"""

import torch
import torch.nn as nn
import torchvision.models as models


class MultiTaskNet(nn.Module):
    """
    Multi-task CNN with shared encoder and dual heads:
    - Crop classification head (softmax)
    - Moisture regression head (sigmoid)
    """

    def __init__(self, backbone_name="resnet50", num_classes=13,
                 in_channels=4, pretrained=True, dropout=0.3):
        super().__init__()
        self.backbone_name = backbone_name
        self.num_classes = num_classes

        # Build backbone
        if "resnet" in backbone_name:
            self.features, feat_dim = self._build_resnet(
                backbone_name, in_channels, pretrained)
        elif "efficientnet" in backbone_name:
            self.features, feat_dim = self._build_efficientnet(
                backbone_name, in_channels, pretrained)
        else:
            raise ValueError(f"Unsupported backbone: {backbone_name}")

        # Crop classification head
        self.crop_head = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(feat_dim, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout * 0.5),
            nn.Linear(256, num_classes),
        )

        # Moisture regression head
        self.moisture_head = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(feat_dim, 128),
            nn.ReLU(inplace=True),
            nn.Linear(128, 1),
            nn.Sigmoid(),
        )

        self._initialize_heads()

    def _build_resnet(self, name, in_channels, pretrained):
        """Build ResNet backbone with modified first conv for multi-band input."""
        weights = "IMAGENET1K_V1" if pretrained else None

        if name == "resnet18":
            backbone = models.resnet18(weights=weights)
        elif name == "resnet34":
            backbone = models.resnet34(weights=weights)
        elif name == "resnet50":
            backbone = models.resnet50(weights=weights)
        else:
            backbone = models.resnet50(weights=weights)

        feat_dim = backbone.fc.in_features

        # Modify first conv layer for multi-band input
        if in_channels != 3:
            old_conv = backbone.conv1
            new_conv = nn.Conv2d(in_channels, 64, kernel_size=7,
                                 stride=2, padding=3, bias=False)
            with torch.no_grad():
                # Copy RGB weights and average for extra channels
                new_conv.weight[:, :3] = old_conv.weight
                if in_channels > 3:
                    for c in range(3, in_channels):
                        new_conv.weight[:, c] = old_conv.weight.mean(dim=1)
            backbone.conv1 = new_conv

        # Remove final FC layer
        features = nn.Sequential(*list(backbone.children())[:-1])
        return features, feat_dim

    def _build_efficientnet(self, name, in_channels, pretrained):
        """Build EfficientNet backbone."""
        try:
            import timm
            model = timm.create_model(
                name.replace("_", "-") if "efficientnet" in name else "efficientnet_b0",
                pretrained=pretrained, in_chans=in_channels,
                num_classes=0,  # remove classifier
            )
            feat_dim = model.num_features
            return model, feat_dim
        except ImportError:
            print("timm not available, falling back to ResNet50")
            return self._build_resnet("resnet50", in_channels, pretrained)

    def _initialize_heads(self):
        """Initialize task head weights."""
        for head in [self.crop_head, self.moisture_head]:
            for m in head.modules():
                if isinstance(m, nn.Linear):
                    nn.init.kaiming_normal_(m.weight)
                    if m.bias is not None:
                        nn.init.zeros_(m.bias)

    def forward(self, x):
        feat = self.features(x)
        feat = feat.view(feat.size(0), -1)  # flatten
        crop_logits = self.crop_head(feat)
        moisture = self.moisture_head(feat).squeeze(-1)
        return crop_logits, moisture

    def get_feature_vector(self, x):
        """Extract feature vector (for visualization/analysis)."""
        feat = self.features(x)
        return feat.view(feat.size(0), -1)


class MultiTaskLoss(nn.Module):
    """Combined loss for multi-task learning."""

    def __init__(self, alpha=0.5, num_classes=13, class_weights=None):
        super().__init__()
        self.alpha = alpha
        if class_weights is not None:
            self.cls_loss = nn.CrossEntropyLoss(weight=class_weights)
        else:
            self.cls_loss = nn.CrossEntropyLoss()
        self.reg_loss = nn.MSELoss()

    def forward(self, crop_logits, crop_targets, moisture_pred, moisture_targets):
        loss_cls = self.cls_loss(crop_logits, crop_targets)
        loss_reg = self.reg_loss(moisture_pred, moisture_targets)
        total_loss = loss_cls + self.alpha * loss_reg
        return total_loss, loss_cls, loss_reg


def build_model(config=None):
    """Build model from config."""
    from src.utils import load_config
    if config is None:
        config = load_config()

    model = MultiTaskNet(
        backbone_name=config["model"]["backbone"],
        num_classes=config["model"]["num_classes"],
        in_channels=config["data"]["num_bands"],
        pretrained=config["model"]["pretrained"],
        dropout=config["model"]["dropout"],
    )
    return model
