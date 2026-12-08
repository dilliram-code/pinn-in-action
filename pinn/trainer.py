"""Training engine: a background-threaded PINN trainer with shared state."""

from __future__ import annotations

import math
import threading
import time

import torch

from .model import PINN


class Job:
    """One training run. Thread-safe reads via ``snapshot``."""

    def __init__(self, job_id: str, config: dict) -> None:
        self.id = job_id
        self.config = config
        self.lock = threading.Lock()
        self._stop = threading.Event()

        torch.manual_seed(int(config.get("seed", 0)))
        self.model = PINN(
            width=int(config.get("width", 64)),
            depth=int(config.get("depth", 4)),
        )

        self.state: dict = {
            "id": job_id,
            "status": "queued",
            "epoch": 0,
            "total_epochs": int(config.get("epochs", 3000)),
            "losses": {"total": None, "pde": None, "ic": None, "bc": None},
            "history": [],
            "elapsed": 0.0,
            "error": None,
            "config": config,
        }
        self.thread: threading.Thread | None = None

    # ------------------------------------------------------------------ lifecycle
    def start(self) -> None:
        self.thread = threading.Thread(target=self._run, name=f"pinn-{self.id}", daemon=True)
        self.thread.start()

    def stop(self) -> None:
        self._stop.set()

    @property
    def stopped(self) -> bool:
        return self._stop.is_set()

    def snapshot(self) -> dict:
        with self.lock:
            return {
                "id": self.state["id"],
                "status": self.state["status"],
                "epoch": self.state["epoch"],
                "total_epochs": self.state["total_epochs"],
                "losses": dict(self.state["losses"]),
                "elapsed": round(self.state["elapsed"], 3),
                "error": self.state["error"],
                "config": dict(self.state["config"]),
                "history": list(self.state["history"]),
            }

    # ------------------------------------------------------------------ training
    def _run(self) -> None:
        cfg = self.config
        alpha = float(cfg.get("alpha", 0.1))
        epochs = int(cfg.get("epochs", 3000))
        lr = float(cfg.get("lr", 1e-3))
        n_col = int(cfg.get("n_col", 2000))
        n_ic = 200
        n_bc = 200
        w_pde = float(cfg.get("w_pde", 1.0))
        w_ic = float(cfg.get("w_ic", 10.0))
        w_bc = float(cfg.get("w_bc", 10.0))

        device = torch.device("cpu")
        model = self.model.to(device)
        model.train()
        optimizer = torch.optim.Adam(model.parameters(), lr=lr)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, epochs))

        record_every = max(1, epochs // 400)
        history: list[dict] = []
        t0 = time.time()

        with self.lock:
            self.state["status"] = "running"

        try:
            for epoch in range(1, epochs + 1):
                if self._stop.is_set():
                    with self.lock:
                        self.state["status"] = "stopped"
                    break

                # Collocation points (physics residual).
                x_col = torch.rand(n_col, 1, requires_grad=True)
                t_col = torch.rand(n_col, 1, requires_grad=True)

                u = model(x_col, t_col)
                ones = torch.ones_like(u)
                u_t = torch.autograd.grad(u, t_col, ones, create_graph=True)[0]
                u_x = torch.autograd.grad(u, x_col, ones, create_graph=True)[0]
                u_xx = torch.autograd.grad(u_x, x_col, ones, create_graph=True)[0]
                residual = u_t - alpha * u_xx
                loss_pde = (residual**2).mean()

                # Initial condition.
                x_ic = torch.rand(n_ic, 1)
                t_ic = torch.zeros_like(x_ic)
                u_ic_pred = model(x_ic, t_ic)
                u_ic_true = torch.sin(math.pi * x_ic)
                loss_ic = ((u_ic_pred - u_ic_true) ** 2).mean()

                # Boundary conditions.
                t_bc = torch.rand(n_bc, 1)
                x_left = torch.zeros(n_bc, 1)
                x_right = torch.ones(n_bc, 1)
                loss_bc = (model(x_left, t_bc) ** 2).mean() + (model(x_right, t_bc) ** 2).mean()

                loss = w_pde * loss_pde + w_ic * loss_ic + w_bc * loss_bc

                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
                scheduler.step()

                elapsed = time.time() - t0

                if epoch == 1 or epoch % record_every == 0 or epoch == epochs:
                    record = {
                        "epoch": epoch,
                        "total": float(loss.item()),
                        "pde": float(loss_pde.item()),
                        "ic": float(loss_ic.item()),
                        "bc": float(loss_bc.item()),
                    }
                    history.append(record)

                with self.lock:
                    self.state["epoch"] = epoch
                    self.state["elapsed"] = elapsed
                    self.state["losses"] = {
                        "total": float(loss.item()),
                        "pde": float(loss_pde.item()),
                        "ic": float(loss_ic.item()),
                        "bc": float(loss_bc.item()),
                    }
                    self.state["history"] = history

            else:
                with self.lock:
                    self.state["status"] = "done"

        except Exception as exc:  # noqa: BLE001 - surface any failure to the UI
            with self.lock:
                self.state["status"] = "error"
                self.state["error"] = f"{type(exc).__name__}: {exc}"
        finally:
            with self.lock:
                if self.state["status"] == "running":
                    self.state["status"] = "stopped"
                self.state["elapsed"] = time.time() - t0
                self.state["history"] = history
