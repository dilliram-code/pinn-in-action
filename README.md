# PINN in Action

A small, self-contained **Physics-Informed Neural Network** that learns the 1D heat
equation from physics alone, with a modern responsive dashboard that visualizes
training live.

![stack](https://img.shields.io/badge/PyTorch-2.x-EE4C2C) ![stack](https://img.shields.io/badge/FastAPI-0.115-009688) ![stack](https://img.shields.io/badge/frontend-vanilla%20JS-f7df1e)

## The problem

We solve the 1D heat (diffusion) equation

```
u_t = α u_xx,      x ∈ [0, 1],  t ∈ [0, 1]
u(x, 0) = sin(π x)
u(0, t) = u(1, t) = 0
```

which has the exact solution

```
u(x, t) = sin(π x) · exp(-α π² t)
```

The PINN never sees that formula. It learns `u(x, t)` by minimising the PDE
residual `u_t - α u_xx` plus the initial/boundary condition mismatches, using
automatic differentiation.

## Features

- **PyTorch PINN** (tanh MLP) with a weighted physics + IC + BC loss.
- **FastAPI backend** that trains in a background thread and exposes a small JSON API.
- **Live dashboard** with:
  - `u(x,t)` heatmap with hover read-out,
  - log-scale loss convergence chart (total / PDE / IC / BC),
  - time-slice comparison of PINN vs. exact solution,
  - relative L2 and max-error metrics,
  - tunable α, epochs, learning rate and network width.
- **Responsive layout** — two-column desktop grid that collapses to a single column on
  tablet/mobile, with high-DPI canvas rendering.
- **Light & dark themes** — a toggle in the header, persisted to `localStorage` and
  initialised from your OS preference. The canvas charts recolor too, not just the CSS.
- **Zero frontend build step** — plain HTML/CSS/JS, no npm install required.

## Quick start

```bash
# 1. install dependencies (torch, fastapi, uvicorn)
pip install -r requirements.txt

# 2. run the app
./run.sh
# or: python3 app.py
```

Open <http://127.0.0.1:8000>. Training starts automatically on page load.

## Project layout

```
pinn-in-action/
├── app.py              # FastAPI app + API routes + static serving
├── pinn/
│   ├── model.py        # PINN MLP, exact solution, grid prediction
│   └── trainer.py      # background training job with shared state
├── static/
│   ├── index.html      # dashboard shell
│   ├── styles.css      # modern responsive design
│   └── app.js          # polling, canvas charts, interactions
├── requirements.txt
└── run.sh
```

## API

| Method | Path | Purpose |
| --- | --- | --- |
| `GET` | `/api/health` | Health check |
| `POST` | `/api/train` | Start training with a config body |
| `GET` | `/api/jobs/{id}` | Training status, losses, history |
| `GET` | `/api/jobs/{id}/field` | Predicted + exact field grids and error metrics |
| `POST` | `/api/jobs/{id}/stop` | Stop a running job |

Example config:

```json
{
  "alpha": 0.1,
  "epochs": 3000,
  "lr": 0.001,
  "width": 64,
  "depth": 4,
  "n_col": 2000,
  "seed": 0
}
```

## How it works

1. **Collocation points** are sampled in the space-time domain. The network predicts
   `u`, and `u_t`, `u_xx` come from `torch.autograd.grad`.
2. **Loss** = `w_pde·MSE(u_t − αu_xx) + w_ic·MSE(u − sin(πx)) + w_bc·MSE(u|∂Ω)`.
3. **Every epoch** updates a shared state dict; the frontend polls status and field
   endpoints, so charts and the heatmap animate while training runs.
4. **Metrics** compare the prediction against the analytic solution (`relative L2`,
   `max |error|`).

## Notes / ideas to extend

- Swap the heat equation for Burgers', Allen–Cahn, or the wave equation in `pinn/`.
- Add Fourier features or a deeper network for harder PDEs.
- Stream updates with WebSockets/SSE instead of polling.
- Export the trained model (`torch.save(job.model.state_dict(), ...)`).
