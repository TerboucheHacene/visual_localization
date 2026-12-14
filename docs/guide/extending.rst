Extending SVL
=============

SVL is designed around small abstract base classes so you can plug in new feature detectors,
descriptors, matchers, or map readers without modifying the localization pipeline.

Custom Keypoint Detector & Descriptor
-------------------------------------

Subclass :class:`~svl.keypoint_pipeline.base.CombinedKeyPointAlgorithm` and return an
:class:`~svl.keypoint_pipeline.typing.ImageKeyPoints` instance from
``detect_and_describe_keypoints``:

.. code-block:: python

   import cv2
   import numpy as np

   from svl.keypoint_pipeline.base import CombinedKeyPointAlgorithm
   from svl.keypoint_pipeline.typing import ImageKeyPoints


   class ORBAlgorithm(CombinedKeyPointAlgorithm):
       def __init__(self, nfeatures: int = 1000) -> None:
           super().__init__()
           self.orb = cv2.ORB_create(nfeatures=nfeatures)

       def detect_keypoints(self, image: np.ndarray) -> np.ndarray:
           kps = self.orb.detect(image, None)
           return np.array([kp.pt for kp in kps], dtype=np.float32)

       def describe_keypoints(
           self, image: np.ndarray, keypoints: np.ndarray
       ) -> np.ndarray:
           cv_kps = [cv2.KeyPoint(float(x), float(y), 1.0) for x, y in keypoints]
           _, descs = self.orb.compute(image, cv_kps)
           return descs

       def detect_and_describe_keypoints(self, image: np.ndarray) -> ImageKeyPoints:
           kps, descs = self.orb.detectAndCompute(image, None)
           pts = np.array([kp.pt for kp in kps], dtype=np.float32)
           scores = np.array([kp.response for kp in kps], dtype=np.float32)
           return ImageKeyPoints(
               keypoints=pts,
               descriptors=descs,
               scores=scores,
               image_size=(image.shape[0], image.shape[1]),
           )

Custom Keypoint Matcher
-----------------------

Subclass :class:`~svl.keypoint_pipeline.base.KeyPointMatcher` and return a
``(matches, confidence)`` tuple where ``matches`` is a 1D integer array of length
``len(keypoints1)`` (with ``-1`` indicating unmatched keypoints) and ``confidence`` is a 1D
float array in ``[0, 1]``:

.. code-block:: python

   from typing import Tuple
   import cv2
   import numpy as np

   from svl.keypoint_pipeline.base import KeyPointMatcher
   from svl.keypoint_pipeline.typing import ImageKeyPoints


   class BruteForceHammingMatcher(KeyPointMatcher):
       def __init__(self) -> None:
           super().__init__()
           self.bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)

       def match_keypoints(
           self, keypoints1: ImageKeyPoints, keypoints2: ImageKeyPoints
       ) -> Tuple[np.ndarray, np.ndarray]:
           raw_matches = self.bf.match(keypoints1.descriptors, keypoints2.descriptors)
           matches = np.full(len(keypoints1), -1, dtype=np.int32)
           confidence = np.zeros(len(keypoints1), dtype=np.float32)
           for m in raw_matches:
               matches[m.queryIdx] = m.trainIdx
               confidence[m.queryIdx] = max(0.0, 1.0 - m.distance / 256.0)
           return matches, confidence

Both custom classes can be passed directly into
:class:`~svl.localization.pipeline.Pipeline` or
:class:`~svl.localization.tile_pipeline.TilePipeline`.
