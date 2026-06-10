from contextlib import asynccontextmanager
from pathlib import Path
from typing import Optional

import torch
import yaml
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from api.routes.detect import router as detect_router
from src.inference.predictor import Predictor
from src.models.dual_branch import DualBranchModel

_predictor: Optional[Predictor] = None

CHECKPOINT_PATH = "models/checkpoints/best_model.pth"
CONFIG_PATH = "configs/config.yaml"


def _load_config() -> dict:
    with open(CONFIG_PATH, "r") as f:
        return yaml.safe_load(f)


def get_predictor() -> Predictor:
    global _predictor
    if _predictor is None:
        config = _load_config()
        model = DualBranchModel()
        if Path(CHECKPOINT_PATH).exists():
            ckpt = torch.load(CHECKPOINT_PATH, map_location="cpu", weights_only=False)
            model.load_state_dict(ckpt["model_state_dict"], strict=False)
            print(f"[API] Loaded checkpoint: {CHECKPOINT_PATH}")
        else:
            print(f"[API] WARNING: checkpoint not found at {CHECKPOINT_PATH} — using random weights!")
        model.eval()
        _predictor = Predictor(model, config=config)
        thresh = config.get("inference", {}).get("confidence_threshold", 0.45)
        print(f"[API] Predictor ready  |  threshold={thresh:.2f}")
    return _predictor


@asynccontextmanager
async def lifespan(app: FastAPI):
    _warmup()
    yield


def _warmup():
    predictor = get_predictor()
    import numpy as np
    dummy = np.zeros((224, 224, 3), dtype=np.uint8)
    try:
        predictor.predict(dummy)
    except Exception:
        pass


app = FastAPI(
    title="DeepSight — Image Forgery Detection",
    description="Real-time passive image forgery detection using dual-branch CNN",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(detect_router, prefix="/api/v1", tags=["detection"])


@app.get("/health")
async def health():
    return {"status": "ok"}
