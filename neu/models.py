"""ResNet-50 with a 6-class head. The same seed gives the same initial state in every condition."""
import torch
import torchvision

from . import CLASSES


def build_model(seed, weights="IMAGENET1K_V1"):
    model = torchvision.models.resnet50(weights=weights)
    torch.manual_seed(seed)
    model.fc = torch.nn.Linear(model.fc.in_features, len(CLASSES))
    return model
