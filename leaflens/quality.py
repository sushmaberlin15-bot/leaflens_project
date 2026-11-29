"""Image quality assessment used by manifest building (FR-01) and by the app/CLI warning (FR-05)."""
import numpy as np
from scipy import ndimage
from . import config as C


def _gray(img):
    return np.asarray(img.convert("L"), dtype=np.float32)


def blur_score(img) -> float:
    """Variance of the Laplacian. Low value = blurry."""
    return float(ndimage.laplace(_gray(img)).var())


def brightness(img) -> float:
    return float(_gray(img).mean())


def clutter_score(img) -> float:
    """Fraction of edge pixels in the outer border ring (busy background => high)."""
    g = _gray(img)
    mag = np.hypot(ndimage.sobel(g, axis=1), ndimage.sobel(g, axis=0))
    m = int(0.15 * g.shape[0])
    ring = np.ones_like(g, dtype=bool)
    ring[m:-m, m:-m] = False
    return float((mag[ring] > C.EDGE_THRESHOLD).mean())


def assess_quality(img) -> dict:
    """img must be a preprocessed PIL image."""
    b, br, cl = blur_score(img), brightness(img), clutter_score(img)
    q = {"blur_score": round(b, 2), "brightness": round(br, 2), "clutter_score": round(cl, 3),
         "blurry": b < C.BLUR_THRESHOLD, "too_dark": br < C.DARK_THRESHOLD,
         "cluttered": cl > C.CLUTTER_WARN}
    w = []
    if q["blurry"]:
        w.append("Image looks blurry / out of focus - retake a sharp photo.")
    if q["too_dark"]:
        w.append("Image is too dark - retake in better light.")
    if q["cluttered"]:
        w.append("Background looks busy - place the leaf on a plain background.")
    q["warnings"] = w
    q["usable"] = not (q["blurry"] or q["too_dark"])   # hard gate => abstain
    return q
