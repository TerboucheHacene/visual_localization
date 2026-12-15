import numpy as np

from svl.keypoint_pipeline.matcher import LightGlueMatcher
from svl.keypoint_pipeline.typing import ImageKeyPoints, LightGlueConfig


def test_lightglue_matcher():
    config = LightGlueConfig(features="aliked", filter_threshold=0.1)

    matcher = LightGlueMatcher(config=config)
    assert matcher.config == config
    assert matcher.device.type == config.device

    rng = np.random.default_rng(0)
    keypoints_1 = ImageKeyPoints(
        keypoints=np.array([[10, 20], [30, 40], [50, 60]], dtype=np.float32),
        descriptors=rng.random((3, 128), dtype=np.float32),
        scores=np.array([0.5, 0.6, 0.7], dtype=np.float32),
        image_size=(100, 100),
    )
    keypoints_2 = ImageKeyPoints(
        keypoints=np.array([[11, 21], [31, 41], [70, 80]], dtype=np.float32),
        descriptors=rng.random((3, 128), dtype=np.float32),
        scores=np.array([0.4, 0.5, 0.6], dtype=np.float32),
        image_size=(100, 100),
    )

    matches, confidence = matcher.match_keypoints(keypoints_1, keypoints_2)
    assert isinstance(matches, np.ndarray)
    assert isinstance(confidence, np.ndarray)
    assert matches.shape == (3,)
    assert confidence.shape == (3,)

    # Empty keypoint set edge case
    empty_kp = ImageKeyPoints(
        keypoints=np.zeros((0, 2), dtype=np.float32),
        descriptors=np.zeros((0, 128), dtype=np.float32),
        scores=np.zeros((0,), dtype=np.float32),
        image_size=(100, 100),
    )
    empty_matches, empty_conf = matcher.match_keypoints(empty_kp, keypoints_2)
    assert empty_matches.shape == (0,)
    assert empty_conf.shape == (0,)
