# Physics-Informed Neural Networks (PINNs) with DeepXDE

This repository contains educational implementations, personal study notes, and benchmark problems solved using **Physics-Informed Neural Networks (PINNs)** with the [DeepXDE](https://github.com/lululxvi/deepxde) library.

The goal is to explore mesh-free PDE solving methods applied to classic computational mathematics and fluid flow problems.

---

## Repository Roadmap & Solved Problems

| # | Problem | Equation | Description / Source | Script |
|---|---|---|---|---|
| 01 | **Poisson 1D** | $u''(x) = f(x)$ | Basic benchmark problem (Official DeepXDE example) | [`train`](scripts/01_poisson_1d_train.py) · [`postprocess`](scripts/01_poisson_1d_postprocess.py) |
| 02 | **Poisson 2D** | $\nabla^2 u = f(x,y)$ | 2D extension with Dirichlet and Robin boundary conditions | [`train`](scripts/02_poisson_2d_train.py) · [`postprocess`](scripts/02_poisson_2d_postprocess.py) | 
| ... | ... | ... | ... | ... |

---

## How to Run

> **Prerequisite:** Python environment with [DeepXDE](https://deepxde.readthedocs.io) (and its chosen backend) installed.

1. Clone this repository:
   ```bash
   git clone https://github.com/MateusMitsuo/pinns-deepxde-studies.git
   cd pinns-deepxde-studies
   ```

2. Run the training script for an example (e.g., Poisson 1D):
   ```bash
   python3 scripts/01_poisson_1d_train.py
   ```

3. Run the corresponding post-processing script to generate the plots:
   ```bash
   python3 scripts/01_poisson_1d_postprocess.py
   ```

> **Note on generated output:** Output files are not tracked in this repository. When running the scripts, training data will be saved in `data/` and generated figures in `figures/`.

---

## References & Attribution

This repository relies on the **DeepXDE** library developed by Lu Lu et al. ([GitHub](https://github.com/lululxvi/deepxde) | [Documentation](https://deepxde.readthedocs.io), licensed under LGPL-2.1). The `01_poisson_1d` problem structure is based on the official DeepXDE documentation example.

If you use DeepXDE, please cite the original paper:

```bibtex
@article{lu2021deepxde,
  author  = {Lu, Lu and Meng, Xuhui and Mao, Zhiping and Karniadakis, George Em},
  title   = {{DeepXDE}: A deep learning library for solving differential equations},
  journal = {SIAM Review},
  volume  = {63},
  number  = {1},
  pages   = {208-228},
  year    = {2021},
  doi     = {10.1137/19M1274067}
}
```

## Author
Mateus Mitsuo Goto Dakuzaku - PhD Student in Computational Mathematics / CFD
https://github.com/MateusMitsuo
