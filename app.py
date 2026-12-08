"""FastAPI backend for the PINN in Action dashboard."""

from __future__ import annotations

import threading
import uuid
from pathlib import Path

import torch
import uvicorn
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from pinn.model import PINN, predict_grid
from pinn.trainer import Job

BASE_DIR = Path(__file__).resolve().parent
STATIC_DIR = BASE_DIR / "static"

app = FastAPI(title="PINN in Action", version="1.0.0")

# --------------------------------------------------------------------------- state
JOBS: dict[str, Job] = {}
JOBS_LOCK = threading.Lock()
ACTIVE: str | None = None
MAX_JOBS = 8


class TrainConfig(BaseModel):
    alpha: float = Field(0.1, gt=0.0, le=1.0, description="Thermal diffusivity")
    epochs: int = Field(3000, ge=50, le=20000)
    lr: float = Field(1e-3, gt=0.0, le=1e-1)
    width: int = Field(64, ge=8, le=256)
    depth: int = Field(4, ge=1, le=8)
    n_col: int = Field(2000, ge=100, le=10000)
    seed: int = Field(0, ge=0, le=1_000_000)
    w_pde: float = 1.0
    w_ic: float = 10.0
    w_bc: float = 10.0


# --------------------------------------------------------------------------- routes
@app.get("/api/health")
def health() -> dict:
    return {"ok": True, "torch": torch.__version__}


@app.post("/api/train")
def train(cfg: TrainConfig) -> dict:
    global ACTIVE

    with JOBS_LOCK:
        # Stop the currently running job before starting a new one.
        if ACTIVE and ACTIVE in JOBS:
            JOBS[ACTIVE].stop()

        job_id = uuid.uuid4().hex[:10]
        job = Job(job_id, cfg.model_dump())
        JOBS[job_id] = job
        ACTIVE = job_id

        # Keep the registry small.
        while len(JOBS) > MAX_JOBS:
            oldest = next(iter(JOBS))
            if oldest == ACTIVE:
                break
            JOBS.pop(oldest, None)

    job.start()
    return {"job_id": job_id, "config": cfg.model_dump()}


@app.get("/api/jobs/{job_id}")
def job_status(job_id: str) -> dict:
    job = JOBS.get(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail="Unknown job")
    return job.snapshot()


@app.post("/api/jobs/{job_id}/stop")
def stop_job(job_id: str) -> dict:
    job = JOBS.get(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail="Unknown job")
    job.stop()
    return {"ok": True}


@app.get("/api/jobs/{job_id}/field")
def field(job_id: str, nx: int = 96, nt: int = 80) -> dict:
    job = JOBS.get(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail="Unknown job")

    nx = max(16, min(nx, 200))
    nt = max(16, min(nt, 160))

    # Snapshot weights quickly so training can continue in parallel.
    with job.lock:
        state_dict = {k: v.detach().cpu().clone() for k, v in job.model.state_dict().items()}
        cfg = dict(job.config)

    model = PINN(width=int(cfg.get("width", 64)), depth=int(cfg.get("depth", 4)))
    model.load_state_dict(state_dict)
    model.eval()

    with torch.no_grad():
        grid = predict_grid(model, alpha=float(cfg.get("alpha", 0.1)), nx=nx, nt=nt)

    grid["epoch"] = job.snapshot()["epoch"]
    return grid


# --------------------------------------------------------------------------- static
app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")


@app.get("/")
def index() -> FileResponse:
    return FileResponse(STATIC_DIR / "index.html")


def main() -> None:
    uvicorn.run("app:app", host="127.0.0.1", port=8000, reload=False)


if __name__ == "__main__":
    main()
