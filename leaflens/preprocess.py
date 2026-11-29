"""Single preprocessing path shared by training, evaluation, CLI and the web app (NFR-02)."""
import numpy as np
from PIL import Image, ImageOps
from .config import IMG_SIZE, USE_GRAYWORLD


class ImageLoadError(Exception):
    pass


def preprocess(img: Image.Image) -> Image.Image:
    """EXIF-rotate-agnostic RGB conversion + fixed-size bilinear resize."""
    img = img.convert("RGB").resize((IMG_SIZE, IMG_SIZE), Image.BILINEAR)
    return gray_world(img) if USE_GRAYWORLD else img


def gray_world(img: Image.Image) -> Image.Image:
    """Gray-world white balance: rescale channels so their means are equal (removes global colour cast)."""
    a = np.asarray(img, dtype=np.float32)
    m = a.reshape(-1, 3).mean(0)
    a = a * (m.mean() / np.maximum(m, 1e-6))
    return Image.fromarray(np.clip(a, 0, 255).astype(np.uint8))


def load_image(src) -> Image.Image:
    """src: path or file-like object. Returns preprocessed PIL image or raises ImageLoadError."""
    try:
        img = Image.open(src)
        img.load()
        img = ImageOps.exif_transpose(img)
        return preprocess(img)
    except Exception as e:  # corrupt file, not an image, missing file ...
        raise ImageLoadError(f"Could not read image: {e}") from e


def random_color_cast(img: Image.Image, rng: np.random.Generator) -> Image.Image:
    """Training-time augmentation that imitates unseen cameras / lighting (mitigation for AT-03)."""
    arr = np.asarray(img, dtype=np.float32)
    gain = rng.uniform(0.75, 1.3, size=3) * rng.uniform(0.65, 1.15)
    arr = np.clip(arr * gain, 0, 255).astype(np.uint8)
    return Image.fromarray(arr)


def warm_cast(img: Image.Image, strength: float = 1.0) -> Image.Image:
    """Deterministic 'new device gives warmer colours' simulation for AT-03."""
    arr = np.asarray(img, dtype=np.float32)
    gain = np.array([1.0 + 0.25 * strength, 1.0, 1.0 - 0.25 * strength])
    return Image.fromarray(np.clip(arr * gain, 0, 255).astype(np.uint8))


def dim_cluttered(img: Image.Image, rng: np.random.Generator) -> Image.Image:
    """Deterministic-ish 'mentor uses a dim, cluttered image' simulation for AT-02."""
    arr = np.asarray(img, dtype=np.float32) * 0.35
    h, w, _ = arr.shape
    from PIL import ImageDraw
    base = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8))
    d = ImageDraw.Draw(base)
    for _ in range(60):  # random coloured strokes / blobs = background clutter
        x, y = rng.integers(0, w), rng.integers(0, h)
        r = int(rng.integers(3, 18))
        col = tuple(int(c) for c in rng.integers(10, 110, size=3))
        if rng.random() < 0.5:
            d.ellipse([x, y, x + r, y + r], fill=col)
        else:
            d.line([x, y, x + int(rng.integers(-40, 40)), y + int(rng.integers(-40, 40))], fill=col, width=2)
    noisy = np.asarray(base, dtype=np.float32) + rng.normal(0, 6, size=(h, w, 3))
    return Image.fromarray(np.clip(noisy, 0, 255).astype(np.uint8))
