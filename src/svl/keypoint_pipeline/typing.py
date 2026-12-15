from __future__ import annotations

from abc import ABC
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Union

import numpy as np
import torch


@dataclass
class DetectorConfig(ABC):
    name: str
    device: str = "cpu"


@dataclass
class ALIKEDConfig(DetectorConfig):
    name: str = "ALIKED"
    device: str = "cpu"
    model_name: str = "aliked-n16rot"
    max_keypoints: int = 2048
    detection_threshold: float = 0.05
    nms_radius: int = 2


@dataclass
class DISKConfig(DetectorConfig):
    name: str = "DISK"
    device: str = "cpu"
    checkpoint: str = "depth"
    max_keypoints: Optional[int] = 2048
    window_size: int = 5
    score_threshold: float = 0.0


@dataclass
class XFeatConfig(DetectorConfig):
    name: str = "XFeat"
    device: str = "cpu"
    max_keypoints: int = 4096
    detection_threshold: float = 0.05


@dataclass
class DeDoDeConfig(DetectorConfig):
    name: str = "DeDoDe"
    device: str = "cpu"
    detector_weights: str = "L-C4-v2"
    descriptor_weights: str = "G-upright"
    max_keypoints: int = 2048


@dataclass
class MatcherConfig(ABC):
    name: str
    device: str = "cpu"


@dataclass
class LightGlueConfig(MatcherConfig):
    name: str = "LightGlue"
    device: str = "cpu"
    features: str = "aliked"
    filter_threshold: float = 0.5
    depth_confidence: float = 0.95
    width_confidence: float = 0.99
    flash: bool = True
    mp: bool = False


@dataclass
class ImageKeyPoints:
    """Class to store keypoints, descriptors, and scores for an image.

    Parameters
    ----------
    keypoints : np.ndarray | torch.Tensor
        keypoints tensor of shape (N, 2)
    descriptors : np.ndarray | torch.Tensor
        descriptors tensor of shape (N, D)
    scores : np.ndarray | torch.Tensor, optional
        scores tensor of shape (N,), by default None
    image_size : Sequence[int], optional
        image size ``(height, width)``, by default None
    """

    keypoints: np.ndarray | torch.Tensor
    descriptors: np.ndarray | torch.Tensor
    scores: np.ndarray | torch.Tensor | None = None
    image_size: Sequence[int] | None = None

    def __post_init__(self) -> None:
        if self.scores is not None:
            assert len(self.keypoints) == len(self.scores)

        self._is_torch = isinstance(self.keypoints, torch.Tensor)

    def __len__(self) -> int:
        return len(self.keypoints)

    def __getitem__(self, index: int) -> ImageKeyPoints:
        return ImageKeyPoints(
            keypoints=self.keypoints[index],
            descriptors=self.descriptors[index],
            scores=self.scores[index] if self.scores is not None else None,
        )

    def attributes(self) -> List[str]:
        return ["keypoints", "descriptors", "scores", "image_size"]

    @property
    def device(self) -> Union[str, torch.device]:
        if isinstance(self.keypoints, torch.Tensor):
            return self.keypoints.device
        return "cpu"

    @property
    def is_torch(self) -> bool:
        return isinstance(self.keypoints, torch.Tensor)

    def to(self, device: Union[str, torch.device]) -> ImageKeyPoints:
        if isinstance(self.keypoints, torch.Tensor) and isinstance(
            self.descriptors, torch.Tensor
        ):
            scores = (
                self.scores.to(device)
                if isinstance(self.scores, torch.Tensor)
                else self.scores
            )
            return ImageKeyPoints(
                keypoints=self.keypoints.to(device),
                descriptors=self.descriptors.to(device),
                scores=scores,
                image_size=self.image_size,
            )
        return self

    def squeeze(self) -> ImageKeyPoints:
        return ImageKeyPoints(
            keypoints=self.keypoints.squeeze(),
            descriptors=self.descriptors.squeeze(),
            scores=self.scores.squeeze() if self.scores is not None else None,
            image_size=self.image_size,
        )

    def add_batch_dimension(self) -> ImageKeyPoints:
        return ImageKeyPoints(
            keypoints=self.keypoints[None, ...],
            descriptors=self.descriptors[None, ...],
            scores=self.scores[None, ...] if self.scores is not None else None,
            image_size=self.image_size,
        )

    def numpy(self) -> ImageKeyPoints:
        self._is_torch = False
        if isinstance(self.keypoints, torch.Tensor) and isinstance(
            self.descriptors, torch.Tensor
        ):
            scores = (
                self.scores.detach().cpu().numpy()
                if isinstance(self.scores, torch.Tensor)
                else self.scores
            )
            return ImageKeyPoints(
                keypoints=self.keypoints.detach().cpu().numpy(),
                descriptors=self.descriptors.detach().cpu().numpy(),
                scores=scores,
                image_size=self.image_size,
            )
        return self

    def to_dict(self, suffix_idx: Optional[int] = None) -> Dict[str, Any]:
        if suffix_idx is not None:
            return {
                f"keypoints{suffix_idx}": self.keypoints,
                f"descriptors{suffix_idx}": self.descriptors,
                f"scores{suffix_idx}": self.scores,
                "image_size": self.image_size,
            }
        return {
            "keypoints": self.keypoints,
            "descriptors": self.descriptors,
            "scores": self.scores,
            "image_size": self.image_size,
        }

    def torch(self) -> ImageKeyPoints:
        self._is_torch = True
        if not self.is_torch:
            return ImageKeyPoints(
                keypoints=torch.as_tensor(self.keypoints, dtype=torch.float32),
                descriptors=torch.as_tensor(self.descriptors, dtype=torch.float32),
                scores=(
                    torch.as_tensor(self.scores, dtype=torch.float32)
                    if self.scores is not None
                    else None
                ),
                image_size=self.image_size,
            )
        return self

    def detach(self) -> ImageKeyPoints:
        if isinstance(self.keypoints, torch.Tensor) and isinstance(
            self.descriptors, torch.Tensor
        ):
            scores = (
                self.scores.detach()
                if isinstance(self.scores, torch.Tensor)
                else self.scores
            )
            return ImageKeyPoints(
                keypoints=self.keypoints.detach(),
                descriptors=self.descriptors.detach(),
                scores=scores,
                image_size=self.image_size,
            )
        return self
