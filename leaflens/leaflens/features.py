"""Feature extractors: (a) simple hand-crafted image features = baseline, (b) pretrained CNN = transfer learning."""
import numpy as np
from PIL import Image
from skimage.feature import local_binary_pattern
from . import config as C
from .preprocess import load_image, preprocess

HANDCRAFTED = "handcrafted"
BACKBONES = ("mobilenet_v3_small", "resnet18")


# ---------------------------------------------------------------- hand-crafted
def handcrafted_features(img: Image.Image) -> np.ndarray:
    """HSV colour histogram + RGB stats + gradient-orientation histogram + LBP texture + hue ratios."""
    hsv = np.asarray(img.convert("HSV"), dtype=np.float32)
    h, s, v = hsv[..., 0] / 255.0, hsv[..., 1] / 255.0, hsv[..., 2] / 255.0
    hist, _ = np.histogramdd(np.stack([h.ravel(), s.ravel(), v.ravel()], 1),
                             bins=(8, 4, 4), range=((0, 1), (0, 1), (0, 1)))
    hist = hist.ravel() / hist.sum()
    rgb = np.asarray(img, dtype=np.float32) / 255.0
    stats = np.concatenate([rgb.reshape(-1, 3).mean(0), rgb.reshape(-1, 3).std(0)])
    gray = rgb.mean(2)
    gy, gx = np.gradient(gray)
    mag, ang = np.hypot(gx, gy), (np.arctan2(gy, gx) % np.pi)
    oh, _ = np.histogram(ang, bins=9, range=(0, np.pi), weights=mag)
    oh = oh / (oh.sum() + 1e-9)
    lbp = local_binary_pattern((gray * 255).astype(np.uint8), 8, 1, "uniform")
    lh, _ = np.histogram(lbp, bins=10, range=(0, 10))
    lh = lh / lh.sum()
    sat = s > 0.25
    deg = h * 360.0
    n = max(sat.sum(), 1)
    ratios = np.array([((deg > 70) & (deg < 170) & sat).sum() / n,      # green
                       ((deg >= 40) & (deg <= 70) & sat).sum() / n,     # yellow
                       ((deg >= 8) & (deg < 40) & sat).sum() / n,       # orange/brown
                       (v < 0.25).mean()])                              # dark pixels
    return np.concatenate([hist, stats, oh, lh, ratios]).astype(np.float32)


# ---------------------------------------------------------------- transfer learning
_TORCH_CACHE = {}


def _torch_backbone(name):
    if name in _TORCH_CACHE:
        return _TORCH_CACHE[name]
    try:
        import torch
        import torchvision.models as tvm
    except ImportError as e:
        raise RuntimeError("PyTorch/torchvision not installed. Run: pip install torch torchvision") from e
    if name == "mobilenet_v3_small":
        m = tvm.mobilenet_v3_small(weights=tvm.MobileNet_V3_Small_Weights.DEFAULT)
        body = torch.nn.Sequential(m.features, m.avgpool, torch.nn.Flatten())
    elif name == "resnet18":
        m = tvm.resnet18(weights=tvm.ResNet18_Weights.DEFAULT)
        m.fc = torch.nn.Identity()
        body = m
    else:
        raise ValueError(f"unknown backbone {name}")
    body.eval()
    _TORCH_CACHE[name] = body
    return body


def cnn_features(images, name, batch=32) -> np.ndarray:
    body = _torch_backbone(name)      # raises a clear RuntimeError if torch is missing
    import torch
    mean = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
    out = []
    with torch.no_grad():
        for i in range(0, len(images), batch):
            x = np.stack([np.asarray(im, dtype=np.float32) / 255.0 for im in images[i:i + batch]])
            x = torch.from_numpy(x).permute(0, 3, 1, 2)
            out.append(body((x - mean) / std).numpy())
    return np.vstack(out)


# ---------------------------------------------------------------- public API
def extract_batch(extractor: str, images) -> np.ndarray:
    images = [preprocess(im) for im in images]          # idempotent, keeps NFR-02
    if extractor == HANDCRAFTED:
        return np.stack([handcrafted_features(im) for im in images])
    return cnn_features(images, extractor)


def get_features(df, extractor: str, use_cache=True) -> np.ndarray:
    """Features for df rows (needs columns image_id, filename). Cached on disk per extractor."""
    cache = C.PROCESSED / f"features_{extractor}_{C.PREPROCESS_VERSION}.npz"
    store = {}
    if use_cache and cache.exists():
        z = np.load(cache, allow_pickle=True)
        store = dict(zip(z["ids"].tolist(), z["X"]))
    todo = [r for r in df.itertuples() if r.image_id not in store]
    if todo:
        imgs = [load_image(C.IMG_DIR / r.filename) for r in todo]
        X = extract_batch(extractor, imgs)
        for r, x in zip(todo, X):
            store[r.image_id] = x
        if use_cache:
            ids = np.array(list(store.keys()), dtype=object)
            np.savez(cache, ids=ids, X=np.stack([store[i] for i in ids]))
    return np.stack([store[i] for i in df.image_id])
