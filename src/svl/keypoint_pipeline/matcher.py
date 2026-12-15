from __future__ import annotations

from typing import Tuple

import kornia.feature as KF
import numpy as np
import torch

from svl.keypoint_pipeline.base import KeyPointMatcher
from svl.keypoint_pipeline.typing import ImageKeyPoints, LightGlueConfig


class LightGlueMatcher(KeyPointMatcher):
    """LightGlue keypoint matcher powered by Kornia.

    Parameters
    ----------
    config : LightGlueConfig
        Configuration for LightGlue.
    """

    def __init__(self, config: LightGlueConfig) -> None:
        super().__init__()
        self.config = config
        self.device = torch.device(config.device)
        self.matcher = (
            KF.LightGlue(
                features=config.features,
                filter_threshold=config.filter_threshold,
                depth_confidence=config.depth_confidence,
                width_confidence=config.width_confidence,
                flash=config.flash,
                mp=config.mp,
            )
            .eval()
            .to(self.device)
        )

    def match_keypoints(
        self, keypoints_1: ImageKeyPoints, keypoints_2: ImageKeyPoints
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Match keypoints between two sets of local features using LightGlue.

        Parameters
        ----------
        keypoints_1 : ImageKeyPoints
            Keypoints and descriptors from the first (query) image.
        keypoints_2 : ImageKeyPoints
            Keypoints and descriptors from the second (reference) image.

        Returns
        -------
        Tuple[np.ndarray, np.ndarray]
            ``(matches, confidence)`` arrays of length ``len(keypoints_1)`` where
            ``matches[i]`` is the matched keypoint index in ``keypoints_2`` or ``-1``
            if unmatched, and ``confidence[i]`` is the match score in ``[0, 1]``.
        """
        if keypoints_1.image_size is None or keypoints_2.image_size is None:
            raise ValueError("image_size must be set on both ImageKeyPoints objects.")

        n1 = len(keypoints_1)
        n2 = len(keypoints_2)
        if n1 == 0 or n2 == 0:
            return (
                np.full((n1,), -1, dtype=np.int64),
                np.zeros((n1,), dtype=np.float32),
            )

        kp1 = keypoints_1.torch().to(self.device).add_batch_dimension()
        kp2 = keypoints_2.torch().to(self.device).add_batch_dimension()

        # Kornia LightGlue expects image_size as (width, height), whereas ImageKeyPoints stores (height, width).
        h1, w1 = int(keypoints_1.image_size[0]), int(keypoints_1.image_size[1])
        h2, w2 = int(keypoints_2.image_size[0]), int(keypoints_2.image_size[1])
        size0 = torch.tensor([[w1, h1]], dtype=torch.float32, device=self.device)
        size1 = torch.tensor([[w2, h2]], dtype=torch.float32, device=self.device)

        inputs = {
            "image0": {
                "keypoints": kp1.keypoints,
                "descriptors": kp1.descriptors,
                "image_size": size0,
            },
            "image1": {
                "keypoints": kp2.keypoints,
                "descriptors": kp2.descriptors,
                "image_size": size1,
            },
        }

        with torch.inference_mode():
            preds = self.matcher(inputs)

        matches = preds["matches0"].squeeze(0).detach().cpu().numpy()
        confidence = preds["matching_scores0"].squeeze(0).detach().cpu().numpy()
        return matches, confidence
