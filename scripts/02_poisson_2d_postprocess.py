"""
Post-processing script for 2D Poisson Physics-Informed Neural Networks (PINNs).

Generates PNG figures:
- Side-by-side comparison between exact and predicted 2D solutions
- Spatial distribution of training points (interior vs. boundary)
- Pointwise absolute error map (log scale)
- Training loss convergence (PDE and boundary conditions)
- Relative L2 error history (when available in loss.dat)
"""

from pathlib import Path
from typing import Dict, Optional
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
import numpy as np


def configure_publication_style() -> None:
    """Configure Matplotlib rcParams."""
    plt.rcParams.update(
        {
            "font.family": "serif",
            "mathtext.fontset": "stix",
            "font.size": 11,
            "axes.labelsize": 12,
            "axes.titlesize": 12,
            "legend.fontsize": 10,
            "xtick.labelsize": 10,
            "ytick.labelsize": 10,
            "figure.figsize": (5.5, 4.0),
            "figure.dpi": 150,
            "savefig.dpi": 600,
            "axes.linewidth": 0.9,
            "axes.edgecolor": "black",
            "axes.grid": True,
            "grid.alpha": 0.3,
            "grid.linestyle": "--",
            "grid.linewidth": 0.6,
            "xtick.direction": "in",
            "ytick.direction": "in",
            "xtick.top": True,
            "ytick.right": True,
            "xtick.minor.visible": True,
            "ytick.minor.visible": True,
            "legend.frameon": True,
            "legend.framealpha": 0.95,
            "legend.edgecolor": "0.8",
            "legend.fancybox": False,
        }
    )


def exact_solution_2d(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Analytical solution for the 2D Poisson benchmark: u(x, y) = x^2 + y^2 + 1."""
    return x**2 + y**2 + 1.0


def load_pinn_data(data_dir: Path) -> Dict[str, Optional[np.ndarray]]:
    """
    Load grid predictions, training points, and loss history from .dat files.

    Expected column layouts:
        - solution_2d.dat: [x, y, u_pred] (saved from uniform np.meshgrid)
        - train.dat:       [x_train, y_train, ...]
        - loss.dat:        [step,
                            loss_pde, loss_bc_left, loss_bc_right, loss_bc_bottom, loss_bc_top,
                            test_pde, test_bc_left, test_bc_right, test_bc_bottom, test_bc_top,
                            metric_l2 (optional)]
    """
    if not data_dir.exists():
        raise FileNotFoundError(f"Data directory not found: '{data_dir.resolve()}'")

    sol_data = np.atleast_2d(np.loadtxt(data_dir / "solution_2d.dat"))
    train_data = np.atleast_2d(np.loadtxt(data_dir / "train.dat"))
    loss_data = np.atleast_2d(np.loadtxt(data_dir / "loss.dat"))

    x_flat = sol_data[:, 0]
    y_flat = sol_data[:, 1]
    u_pred_flat = sol_data[:, 2]

    # Reconstruct 2D grid matching default np.meshgrid(x, y, indexing="xy")
    nx = len(np.unique(x_flat))
    ny = len(np.unique(y_flat))
    X = x_flat.reshape(ny, nx)
    Y = y_flat.reshape(ny, nx)
    u_pred = u_pred_flat.reshape(ny, nx)
    u_exact = exact_solution_2d(X, Y)

    loss_pde = loss_data[:, 1]
    loss_bc_left = loss_data[:, 2]
    loss_bc_right = loss_data[:, 3]
    loss_bc_bottom = loss_data[:, 4]
    loss_bc_top = loss_data[:, 5]
    loss_total = loss_pde + loss_bc_left + loss_bc_right + loss_bc_bottom + loss_bc_top

    metric_l2 = loss_data[:, 11] if loss_data.shape[1] >= 12 else None

    return {
        "X": X,
        "Y": Y,
        "u_exact": u_exact,
        "u_pred": u_pred,
        "x_train": train_data[:, 0],
        "y_train": train_data[:, 1],
        "steps": loss_data[:, 0],
        "loss_pde": loss_pde,
        "loss_bc_left": loss_bc_left,
        "loss_bc_right": loss_bc_right,
        "loss_bc_bottom": loss_bc_bottom,
        "loss_bc_top": loss_bc_top,
        "loss_total": loss_total,
        "metric_l2": metric_l2,
    }


def compute_error_metrics(u_exact: np.ndarray, u_pred: np.ndarray) -> Dict[str, float]:
    """Compute global accuracy metrics between exact and predicted solutions."""
    abs_error = np.abs(u_exact - u_pred)
    exact_norm = np.linalg.norm(u_exact.ravel(), ord=2)
    rel_l2 = (
        np.linalg.norm((u_exact - u_pred).ravel(), ord=2) / exact_norm
        if exact_norm > 0.0
        else np.nan
    )
    l_inf = float(np.max(abs_error))
    rmse = float(np.sqrt(np.mean(abs_error**2)))

    return {
        "relative_l2": float(rel_l2),
        "linf": l_inf,
        "rmse": rmse,
    }


def save_figure(
    fig: plt.Figure,
    output_dir: Path,
    filename: str,
    show: bool = False,
) -> None:
    """Save figure as PNG and close it to free memory."""
    output_dir.mkdir(parents=True, exist_ok=True)
    filepath = output_dir / f"{filename}.png"
    fig.savefig(filepath, bbox_inches="tight", pad_inches=0.05)

    if show:
        plt.show()
    plt.close(fig)


def plot_solution_comparison(
    data: Dict[str, Optional[np.ndarray]],
    output_dir: Path,
    show: bool = False,
) -> None:
    """Plot exact solution versus PINN prediction on a shared color scale."""
    X = data["X"]
    Y = data["Y"]
    u_exact = data["u_exact"]
    u_pred = data["u_pred"]

    vmin = float(min(np.min(u_exact), np.min(u_pred)))
    vmax = float(max(np.max(u_exact), np.max(u_pred)))
    levels = np.linspace(vmin, vmax, 50)

    fig, axes = plt.subplots(1, 2, figsize=(9.6, 4.0), sharey=True, constrained_layout=True)

    cf_exact = axes[0].contourf(X, Y, u_exact, levels=levels, cmap="viridis")
    axes[0].set_title(r"Exact Solution $u_{\mathrm{exact}}(x, y)$")
    axes[0].set_xlabel(r"$x$")
    axes[0].set_ylabel(r"$y$")
    axes[0].set_aspect("equal")
    axes[0].grid(False)

    axes[1].contourf(X, Y, u_pred, levels=levels, cmap="viridis")
    axes[1].set_title(r"PINN Prediction $u_{\mathrm{PINN}}(x, y)$")
    axes[1].set_xlabel(r"$x$")
    axes[1].set_aspect("equal")
    axes[1].grid(False)

    cbar = fig.colorbar(cf_exact, ax=axes, shrink=0.88, pad=0.03)
    cbar.set_label(r"$u(x, y)$")

    save_figure(fig, output_dir, "solution_comparison", show=show)


def plot_training_points(
    data: Dict[str, Optional[np.ndarray]],
    output_dir: Path,
    show: bool = False,
) -> None:
    """Plot the spatial distribution of interior and boundary training points."""
    x_train = data["x_train"]
    y_train = data["y_train"]
    x_min, x_max = float(np.min(data["X"])), float(np.max(data["X"]))
    y_min, y_max = float(np.min(data["Y"])), float(np.max(data["Y"]))

    on_boundary = (
        np.isclose(x_train, x_min)
        | np.isclose(x_train, x_max)
        | np.isclose(y_train, y_min)
        | np.isclose(y_train, y_max)
    )
    interior = ~on_boundary

    fig, ax = plt.subplots(figsize=(5.2, 4.5))

    ax.scatter(
        x_train[interior],
        y_train[interior],
        color="#0072B2",
        s=14,
        alpha=0.85,
        edgecolors="none",
        label=f"Interior Points (N = {np.sum(interior)})",
        zorder=2,
    )
    ax.scatter(
        x_train[on_boundary],
        y_train[on_boundary],
        color="#D55E00",
        s=18,
        alpha=0.9,
        edgecolors="white",
        linewidths=0.3,
        label=f"Boundary Points (N = {np.sum(on_boundary)})",
        zorder=3,
    )

    ax.set_xlabel(r"$x$")
    ax.set_ylabel(r"$y$")
    ax.set_aspect("equal")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, 1.16), ncol=2, fontsize=9)

    save_figure(fig, output_dir, "training_points_distribution", show=show)


def plot_pointwise_error(
    data: Dict[str, Optional[np.ndarray]],
    output_dir: Path,
    show: bool = False,
) -> None:
    """Plot the 2D pointwise absolute error field on a logarithmic color scale."""
    X = data["X"]
    Y = data["Y"]
    abs_error = np.abs(data["u_exact"] - data["u_pred"])

    positive_err = abs_error[abs_error > 0.0]
    vmin = float(max(np.min(positive_err), 1e-12)) if positive_err.size > 0 else 1e-12
    vmax = float(max(np.max(abs_error), vmin * 10.0))
    safe_error = np.clip(abs_error, vmin, vmax)

    fig, ax = plt.subplots(figsize=(5.6, 4.4))

    mesh = ax.pcolormesh(
        X,
        Y,
        safe_error,
        cmap="inferno",
        norm=LogNorm(vmin=vmin, vmax=vmax),
        shading="auto",
    )
    cbar = fig.colorbar(mesh, ax=ax, shrink=0.9)
    cbar.set_label(r"Absolute Error $|u_{\mathrm{exact}} - u_{\mathrm{PINN}}|$")

    ax.set_xlabel(r"$x$")
    ax.set_ylabel(r"$y$")
    ax.set_aspect("equal")
    ax.grid(False)

    save_figure(fig, output_dir, "pointwise_absolute_error", show=show)


def plot_loss_history(
    data: Dict[str, Optional[np.ndarray]],
    output_dir: Path,
    show: bool = False,
) -> None:
    """Plot training loss decay for total, PDE, and boundary condition terms."""
    fig, ax = plt.subplots()

    ax.plot(
        data["steps"],
        data["loss_total"],
        color="#000000",
        linestyle="-",
        linewidth=1.7,
        label="Total Loss",
    )
    ax.plot(
        data["steps"],
        data["loss_pde"],
        color="#0072B2",
        linestyle="--",
        linewidth=1.5,
        label="PDE Residual Loss",
    )
    ax.plot(
        data["steps"],
        data["loss_bc_left"],
        color="#D55E00",
        linestyle="-.",
        linewidth=1.4,
        label="Left BC Loss (Dirichlet)",
    )
    ax.plot(
        data["steps"],
        data["loss_bc_right"],
        color="#009E73",
        linestyle=":",
        linewidth=1.6,
        label="Right BC Loss (Robin)",
    )
    ax.plot(
        data["steps"],
        data["loss_bc_bottom"],
        color="#CC79A7",
        linestyle="--",
        linewidth=1.3,
        alpha=0.85,
        label="Bottom BC Loss (Robin)",
    )
    ax.plot(
        data["steps"],
        data["loss_bc_top"],
        color="#E69F00",
        linestyle="-.",
        linewidth=1.3,
        alpha=0.9,
        label="Top BC Loss (Robin)",
    )

    ax.set_yscale("log")
    ax.set_xlabel("Training Epochs")
    ax.set_ylabel("Loss Value")
    ax.legend(loc="best", fontsize=8.5, ncol=2)

    save_figure(fig, output_dir, "loss_history", show=show)


def plot_relative_l2_error(
    data: Dict[str, Optional[np.ndarray]],
    output_dir: Path,
    show: bool = False,
) -> None:
    """Plot the relative L2 error evolution across training epochs."""
    if data["metric_l2"] is None:
        print("Skipping relative L2 history plot (no metric column found in loss.dat).")
        return

    fig, ax = plt.subplots()

    ax.plot(
        data["steps"],
        data["metric_l2"],
        color="#CC79A7",
        linestyle="-",
        linewidth=1.7,
        label=r"Relative $L_2$ Error",
    )

    ax.set_yscale("log")
    ax.set_xlabel("Training Epochs")
    ax.set_ylabel(r"Relative $L_2$ Error")
    ax.legend(loc="best")

    save_figure(fig, output_dir, "relative_l2_error_history", show=show)


def main() -> None:
    """Execute the 2D PINN post-processing pipeline."""
    data_dir = Path("data")
    output_dir = Path("figures")
    show_figures = False

    configure_publication_style()
    data = load_pinn_data(data_dir)

    metrics = compute_error_metrics(data["u_exact"], data["u_pred"])
    print("Error Metrics Summary:")
    print(f"  Relative L2 Error : {metrics['relative_l2']:.4e}")
    print(f"  L_inf Error       : {metrics['linf']:.4e}")
    print(f"  RMSE              : {metrics['rmse']:.4e}")

    plot_solution_comparison(data, output_dir, show=show_figures)
    plot_training_points(data, output_dir, show=show_figures)
    plot_pointwise_error(data, output_dir, show=show_figures)
    plot_loss_history(data, output_dir, show=show_figures)
    plot_relative_l2_error(data, output_dir, show=show_figures)

    print(f"Figures saved successfully to '{output_dir.resolve()}'.")


if __name__ == "__main__":
    main()
