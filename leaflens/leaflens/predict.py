"""Inference with quality warning, confidence and abstention (FR-05, NFR-03)."""
from . import config as C
from .preprocess import load_image, ImageLoadError
from .quality import assess_quality


def predict_image(src, model) -> dict:
    """src: path / file-like / PIL image. Never raises for bad input - returns status='error'."""
    try:
        img = src if hasattr(src, "convert") else load_image(src)
    except ImageLoadError as e:
        return {"status": "error", "message": str(e), "scope_notice": C.SCOPE_NOTICE}
    q = assess_quality(img)
    p = model.predict_proba([img])[0]
    order = p.argsort()[::-1]
    top, conf = model.classes[order[0]], float(p[order[0]])
    reasons = []
    if not q["usable"]:
        reasons += [w for w in q["warnings"] if "cluttered" not in w and "Background" not in w]
    if conf < model.abstain_threshold:
        reasons.append(f"Confidence {conf:.2f} is below the abstention threshold {model.abstain_threshold:.2f}.")
    abstain = bool(reasons)
    return {"status": "abstain" if abstain else "ok",
            "label": None if abstain else top,
            "top_guess": top, "confidence": round(conf, 3),
            "probabilities": {model.classes[i]: round(float(p[i]), 3) for i in order},
            "quality": q, "warnings": q["warnings"], "reasons": reasons,
            "model_version": model.version, "scope_notice": C.SCOPE_NOTICE,
            "disclaimer": "Visual pattern only - not a disease diagnosis."}
