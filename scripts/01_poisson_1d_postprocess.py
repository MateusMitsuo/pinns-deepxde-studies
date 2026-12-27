"""
Post-processing script for 1D Physics-Informed Neural Networks (PINNs).

Generates PNG figures:
- Comparison between exact and predicted solutions
- Spatial distribution of training points
- Pointwise absolute error
- Training loss convergence (PDE and boundary conditions)
- Relative L2 error
"""

from pathlib import Path
from typing import Dict
import matplotlib.pyplot as plt
from matplotlib.ticker import NullLocator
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


def load_pinn_data(data_dir: Path) -> Dict[str, np.ndarray]:
    """
    Load test, training, and loss history datasets from .dat files.

    Expected column layouts:
        - test.dat:  [x, u_exact, u_pred]
        - train.dat: [x_train, u_train]
        - loss.dat:  [step, loss_pde, loss_bc_left, loss_bc_right, ..., metric_l2]
    """
    if not data_dir.exists():
        raise FileNotFoundError(f"Data directory not found: '{data_dir.resolve()}'")

    test_data = np.atleast_2d(np.loadtxt(data_dir / "test.dat"))
    train_data = np.atleast_2d(np.loadtxt(data_dir / "train.dat"))
    loss_data = np.atleast_2d(np.loadtxt(data_dir / "loss.dat"))

    # Sort test points by spatial coordinate x for continuous line plotting
    sort_idx = np.argsort(test_data[:, 0])
    x_test = test_data[sort_idx, 0]
    u_exact = test_data[sort_idx, 1]
    u_pred = test_data[sort_idx, 2]

    loss_pde = loss_data[:, 1]
    loss_bc_left = loss_data[:, 2]
    loss_bc_right = loss_data[:, 3]
    loss_total = loss_pde + loss_bc_left + loss_bc_right

    return {
        "x_test": x_test,
        "u_exact": u_exact,
        "u_pred": u_pred,
        "x_train": train_data[:, 0],
        "u_train": train_data[:, 1],
        "steps": loss_data[:, 0],
        "loss_pde": loss_pde,
        "loss_bc_left": loss_bc_left,
        "loss_bc_right": loss_bc_right,
        "loss_total": loss_total,
        "metric_l2": loss_data[:, 7],
    }


def compute_error_metrics(u_exact: np.ndarray, u_pred: np.ndarray) -> Dict[str, float]:
    """Compute global accuracy metrics between exact and predicted solutions."""
    abs_error = np.abs(u_exact - u_pred)
    exact_norm = np.linalg.norm(u_exact, ord=2)
    rel_l2 = (
        np.linalg.norm(u_exact - u_pred, ord=2) / exact_norm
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
    data: Dict[str, np.ndarray],
    output_dir: Path,
    show: bool = False,
) -> None:
    """Plot exact solution versus PINN prediction at inference points."""
    fig, ax = plt.subplots()

    ax.plot(
        data["x_test"],
        data["u_pred"],
        color="#D55E00",
        linestyle="-",
        linewidth=1.6,
        marker="o",
        markersize=4.0,
        markerfacecolor="#D55E00",
        markeredgecolor="white",
        markeredgewidth=0.4,
        label="PINN Prediction",
        zorder=2,
    )
    ax.plot(
        data["x_test"],
        data["u_exact"],
        color="#000000",
        linestyle="--",
        linewidth=1.8,
        label="Exact Solution",
        zorder=3,
    )

    ax.set_xlabel(r"$x$")
    ax.set_ylabel(r"$u(x)$")
    ax.legend(loc="best")

    save_figure(fig, output_dir, "solution_comparison", show=show)


def plot_training_points(
    data: Dict[str, np.ndarray],
    output_dir: Path,
    show: bool = False,
) -> None:
    """Plot the spatial distribution of training points across the 1D domain."""
    x_train = np.sort(data["x_train"])
    x_min = float(np.min(data["x_test"]))
    x_max = float(np.max(data["x_test"]))

    fig, ax = plt.subplots(figsize=(5.5, 1.9))

    ax.plot(
        [x_min, x_max],
        [0.0, 0.0],
        color="#4D4D4D",
        linewidth=1.0,
        zorder=1,
    )
    ax.scatter(
        x_train,
        np.zeros_like(x_train),
        color="#0072B2",
        s=28,
        edgecolors="white",
        linewidths=0.4,
        zorder=2,
        label=f"Training Points (N = {len(x_train)})",
    )

    ax.set_ylim(-0.35, 0.75)
    ax.set_yticks([])
    ax.yaxis.set_minor_locator(NullLocator())
    ax.grid(axis="y", visible=False)
    ax.set_xlabel(r"$x$")
    ax.legend(loc="upper right")

    save_figure(fig, output_dir, "training_points_distribution", show=show)


def plot_pointwise_error(
    data: Dict[str, np.ndarray],
    output_dir: Path,
    show: bool = False,
) -> None:
    """Plot pointwise absolute error on a logarithmic scale."""
    abs_error = np.abs(data["u_exact"] - data["u_pred"])

    fig, ax = plt.subplots()

    ax.plot(
        data["x_test"],
        abs_error,
        color="#0072B2",
        linestyle="-",
        linewidth=1.6,
        label=r"$|u_{\mathrm{exact}}(x) - u_{\mathrm{PINN}}(x)|$",
    )
    ax.fill_between(
        data["x_test"],
        abs_error,
        color="#0072B2",
        alpha=0.12,
    )

    ax.set_yscale("log")
    ax.set_xlabel(r"$x$")
    ax.set_ylabel(r"Absolute Error $|u_{\mathrm{exact}} - u_{\mathrm{PINN}}|$")
    ax.legend(loc="best")

    save_figure(fig, output_dir, "pointwise_absolute_error", show=show)


def plot_loss_history(
    data: Dict[str, np.ndarray],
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
        linewidth=1.5,
        label="Left BC Loss (Dirichlet)",
    )
    ax.plot(
        data["steps"],
        data["loss_bc_right"],
        color="#009E73",
        linestyle=":",
        linewidth=1.7,
        label="Right BC Loss (Robin)",
    )

    ax.set_yscale("log")
    ax.set_xlabel("Training Epochs")
    ax.set_ylabel("Loss Value")
    ax.legend(loc="best")

    save_figure(fig, output_dir, "loss_history", show=show)


def plot_relative_l2_error(
    data: Dict[str, np.ndarray],
    output_dir: Path,
    show: bool = False,
) -> None:
    """Plot the relative L2 error evolution across training epochs."""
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
    """Execute the 1D PINN post-processing pipeline."""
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
