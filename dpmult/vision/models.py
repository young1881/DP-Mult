"""Vision classifiers: ResNet-18 trained from scratch, ViT-B/16 fine-tuned.

Both consume the released object, not the raw image. ResNet-18 is the standard
CIFAR variant (3x3 stem, no max-pool) so it operates directly on 32x32 input;
ViT-B/16 comes pretrained from `timm` and expects 224x224, so the training loop
bilinearly resizes the release after the mechanism has been applied -- the
mechanism itself always acts on the 32x32 tensor (p = 3072).
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class CifarBasicBlock(nn.Module):
    expansion = 1

    def __init__(self, in_planes: int, planes: int, stride: int = 1):
        super().__init__()
        self.conv1 = nn.Conv2d(
            in_planes,
            planes,
            kernel_size=3,
            stride=stride,
            padding=1,
            bias=False,
        )
        self.bn1 = nn.BatchNorm2d(planes)
        self.conv2 = nn.Conv2d(
            planes,
            planes,
            kernel_size=3,
            stride=1,
            padding=1,
            bias=False,
        )
        self.bn2 = nn.BatchNorm2d(planes)

        if stride != 1 or in_planes != (planes * self.expansion):
            self.shortcut = nn.Sequential(
                nn.Conv2d(
                    in_planes,
                    planes * self.expansion,
                    kernel_size=1,
                    stride=stride,
                    bias=False,
                ),
                nn.BatchNorm2d(planes * self.expansion),
            )
        else:
            self.shortcut = nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = F.relu(self.bn1(self.conv1(x)), inplace=True)
        out = self.bn2(self.conv2(out))
        out = out + self.shortcut(x)
        return F.relu(out, inplace=True)


class CifarResNet(nn.Module):
    """ResNet with a 3x3 stem and no max-pool, the usual CIFAR configuration."""

    def __init__(
        self,
        block: type[CifarBasicBlock],
        num_blocks: list[int],
        in_channels: int,
        num_classes: int,
    ):
        super().__init__()
        self.in_planes = 64

        self.conv1 = nn.Conv2d(
            in_channels,
            64,
            kernel_size=3,
            stride=1,
            padding=1,
            bias=False,
        )
        self.bn1 = nn.BatchNorm2d(64)
        self.layer1 = self._make_layer(block, 64, num_blocks[0], stride=1)
        self.layer2 = self._make_layer(block, 128, num_blocks[1], stride=2)
        self.layer3 = self._make_layer(block, 256, num_blocks[2], stride=2)
        self.layer4 = self._make_layer(block, 512, num_blocks[3], stride=2)
        self.linear = nn.Linear(512 * block.expansion, num_classes)

    def _make_layer(
        self,
        block: type[CifarBasicBlock],
        planes: int,
        num_blocks: int,
        stride: int,
    ) -> nn.Sequential:
        layers: list[nn.Module] = []
        strides = [stride] + [1] * (num_blocks - 1)
        for current_stride in strides:
            layers.append(block(self.in_planes, planes, current_stride))
            self.in_planes = planes * block.expansion
        return nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = F.relu(self.bn1(self.conv1(x)), inplace=True)
        out = self.layer1(out)
        out = self.layer2(out)
        out = self.layer3(out)
        out = self.layer4(out)
        out = F.adaptive_avg_pool2d(out, (1, 1))
        out = torch.flatten(out, 1)
        return self.linear(out)


def cifar_resnet18(in_channels: int, num_classes: int) -> CifarResNet:
    return CifarResNet(
        CifarBasicBlock,
        [2, 2, 2, 2],
        in_channels=in_channels,
        num_classes=num_classes,
    )


class ViTModel(nn.Module):
    """Thin wrapper over a `timm` ViT that exposes a backbone/head split.

    The split matters because the two groups take different learning rates: a
    pretrained backbone needs a smaller step than a freshly initialized head.
    """

    def __init__(self, model: nn.Module, timm_name: str):
        super().__init__()
        self.model = model
        self.timm_name = timm_name

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.model(x)

    def backbone_and_head_params(self) -> tuple[list[nn.Parameter], list[nn.Parameter]]:
        if not hasattr(self.model, "head"):
            params = [p for p in self.model.parameters() if p.requires_grad]
            return params, []

        head_module = getattr(self.model, "head")
        head_params = [p for p in head_module.parameters() if p.requires_grad]
        head_param_ids = {id(p) for p in head_params}
        backbone_params = [
            p for p in self.model.parameters() if p.requires_grad and id(p) not in head_param_ids
        ]
        return backbone_params, head_params


def _normalize_model_name(model_name: str) -> str:
    compact = model_name.strip().lower().replace("-", "").replace("_", "")
    aliases = {
        "resnet18": "resnet18",
        "cifarresnet18": "resnet18",
        "vitb16": "vit_b16",
        "vit": "vit_b16",
        "vitbase": "vit_b16",
        "vitbasepatch16": "vit_b16",
    }
    if compact not in aliases:
        raise ValueError(f"Unsupported vision model '{model_name}'. Supported: resnet18, vit_b16")
    return aliases[compact]


def is_vit_model_name(model_name: str) -> bool:
    return _normalize_model_name(model_name) == "vit_b16"


def _resolve_vit_timm_name(pretrained: bool = True) -> str:
    """Pick an available ViT-B/16 checkpoint from the installed timm version.

    timm renames its pretrained tags between releases, so the preferred names
    are tried in order before falling back to a wildcard match.
    """
    try:
        import timm
    except ImportError as exc:
        raise ImportError("timm is required for vit_b16. Install it via: pip install timm") from exc

    preferred = [
        "vit_base_patch16_224.augreg_in21k_ft_in1k",
        "vit_base_patch16_224.orig_in21k_ft_in1k",
        "vit_base_patch16_224.orig_in21k",
        "vit_base_patch16_224.augreg2_in21k_ft_in1k",
        "vit_base_patch16_224",
    ]

    available = set(timm.list_models(pretrained=pretrained))
    for candidate in preferred:
        if candidate in available:
            return candidate

    wildcard = timm.list_models("vit_base_patch16_224*", pretrained=pretrained)
    if len(wildcard) > 0:
        return wildcard[0]

    fallback = timm.list_models("vit_base_patch16_224*", pretrained=False)
    if len(fallback) > 0:
        return fallback[0]

    raise ValueError("No ViT-B/16 checkpoint was found in the installed timm version.")


def build_model(
    model_name: str,
    in_channels: int,
    num_classes: int,
    vit_pretrained: bool = True,
) -> nn.Module:
    key = _normalize_model_name(model_name)

    if key == "resnet18":
        return cifar_resnet18(in_channels=in_channels, num_classes=num_classes)

    # vit_b16
    if in_channels != 3:
        raise ValueError("vit_b16 requires 3-channel inputs.")
    try:
        import timm
    except ImportError as exc:
        raise ImportError("timm is required for vit_b16. Install it via: pip install timm") from exc
    timm_name = _resolve_vit_timm_name(pretrained=vit_pretrained)
    timm_model = timm.create_model(
        timm_name,
        pretrained=vit_pretrained,
        num_classes=num_classes,
    )
    return ViTModel(model=timm_model, timm_name=timm_name)


def split_classifier_params_for_optimizer(
    classifier: nn.Module,
    model_name: str,
) -> dict[str, list[nn.Parameter]]:
    """Group parameters for the optimizer.

    ViT-B/16 is split into `backbone` and `head` so the pretrained trunk can
    take a smaller learning rate; ResNet-18 is trained from scratch and returns
    a single `classifier` group.
    """
    key = _normalize_model_name(model_name)
    if key == "vit_b16" and isinstance(classifier, ViTModel):
        backbone_params, head_params = classifier.backbone_and_head_params()
        return {"backbone": backbone_params, "head": head_params}

    params = [p for p in classifier.parameters() if p.requires_grad]
    return {"classifier": params}
