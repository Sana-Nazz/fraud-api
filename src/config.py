import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def load_config() -> dict:
    cfg = json.loads((ROOT / "config.json").read_text())
    for key in ("data_path", "model_path", "metrics_path"):
        cfg[key] = ROOT / cfg[key]
    cfg["threshold"] = float(os.getenv("FRAUD_THRESHOLD", cfg["threshold"]))
    if not 0.0 <= cfg["threshold"] <= 1.0:
        raise ValueError("threshold must be between 0 and 1")
    return cfg
