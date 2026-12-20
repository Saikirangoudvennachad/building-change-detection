"""Fixed degradations of the labelled robustness benchmark (LEVIR-CD val and test made to look like NAIP).

Parameters were fixed from the NAIP demo statistics before any robust training (docs/robustness.md):
  colour: histogram specification of each image to the pooled histogram of the six NAIP demo images
          (assets/naip_demo_histogram.json; bcd.histmatch)
  blur:   Gaussian blur, sigma 1.5 px (OpenCV, kernel size from sigma). The value in {0.5, 0.75, 1, 1.25, 1.5,
          2, 2.5, 3} whose contrast-normalised sharpness on 16 val images is closest to the NAIP mean (0.104)
  both:   colour, then blur
"""

from __future__ import annotations

import cv2
import numpy as np

from bcd.histmatch import histmatch, reference

BLUR_SIGMA = 1.5
KINDS = ("colour", "blur", "both")


def colour(img: np.ndarray) -> np.ndarray:
    return histmatch(img, reference("naip_demo_histogram.json"))


def blur(img: np.ndarray) -> np.ndarray:
    return cv2.GaussianBlur(img, (0, 0), BLUR_SIGMA)


def degrade(img: np.ndarray, kind: str) -> np.ndarray:
    if kind == "colour":
        return colour(img)
    if kind == "blur":
        return blur(img)
    if kind == "both":
        return blur(colour(img))
    raise ValueError(f"unknown degradation {kind!r}; expected one of {KINDS}")
