"""Experiment journal (T7): every script appends one JSON line with its settings and results."""
import json, platform, sys, time
from .config import EXPERIMENT_LOG


def log_experiment(step: str, **kwargs):
    rec = {"time": time.strftime("%Y-%m-%d %H:%M:%S"), "step": step,
           "python": sys.version.split()[0], "platform": platform.platform(), **kwargs}
    EXPERIMENT_LOG.parent.mkdir(parents=True, exist_ok=True)
    with open(EXPERIMENT_LOG, "a", encoding="utf-8") as f:
        f.write(json.dumps(rec, default=str) + "\n")
    return rec
