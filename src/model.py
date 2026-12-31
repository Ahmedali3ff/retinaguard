"""Model definition and image transforms shared by training, evaluation and export."""
import torch
import torch.nn as nn
from torchvision import transforms
from torchvision.models import MobileNet_V3_Small_Weights, mobilenet_v3_small

NUM_CLASSES = 5
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


def build_backbone(pretrained: bool = True) -> nn.Module:
    weights = MobileNet_V3_Small_Weights.IMAGENET1K_V1 if pretrained else None
    model = mobilenet_v3_small(weights=weights)
    # Keep only the convolutional trunk; the classifier is rebuilt per experiment.
    return model.features


def build_model(num_classes: int = NUM_CLASSES, hidden: int = 0, dropout: float = 0.2,
                pretrained: bool = True) -> nn.Module:
    """Backbone + global average pool + small head.

    hidden=0 gives a single linear layer on the pooled 576-d feature vector. That
    matters for the browser build: with a linear head the Grad-CAM weights are the
    head weights themselves, so the heat map can be computed exactly in JavaScript
    with no autodiff.
    """
    trunk = build_backbone(pretrained=pretrained)
    in_dim = 576

    class Net(nn.Module):
        def __init__(self):
            super().__init__()
            self.features = trunk
            self.pool = nn.AdaptiveAvgPool2d(1)
            self.dropout = nn.Dropout(dropout)
            if hidden:
                self.head = nn.Sequential(nn.Linear(in_dim, hidden), nn.Hardswish(),
                                          nn.Dropout(dropout), nn.Linear(hidden, num_classes))
            else:
                self.head = nn.Linear(in_dim, num_classes)

        def forward(self, x):
            fmap = self.features(x)
            feat = torch.flatten(self.pool(fmap), 1)
            return self.head(self.dropout(feat))

        def features_and_logits(self, x):
            fmap = self.features(x)
            feat = torch.flatten(self.pool(fmap), 1)
            return fmap, feat, self.head(self.dropout(feat))

    return Net()


train_transform = transforms.Compose([
    transforms.RandomResizedCrop(224, scale=(0.82, 1.0), ratio=(0.95, 1.05)),
    transforms.RandomHorizontalFlip(),
    transforms.RandomRotation(15),
    transforms.ColorJitter(brightness=0.15, contrast=0.15, saturation=0.1),
    transforms.ToTensor(),
    transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
])

eval_transform = transforms.Compose([
    transforms.Resize(246),
    transforms.CenterCrop(224),
    transforms.ToTensor(),
    transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
])
