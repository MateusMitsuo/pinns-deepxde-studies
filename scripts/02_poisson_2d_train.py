"""
Poisson 2D with Dirichlet and Robin Boundary Conditions using DeepXDE.

Description:
    2D extension of the Poisson equation benchmark with mixed Dirichlet and
    Robin boundary conditions solved using Physics-Informed Neural Networks (PINNs).

    PDE:
        du_xx + du_yy = 4   in [0, 1] x [0, 1]

    Boundary conditions (with beta > 0):
        Dirichlet (left,   x = 0):  u = y^2 + 1
        Robin     (right,  x = 1):  u + beta * du/dn = y^2 + 2 + 2 * beta
        Robin     (bottom, y = 0):  u + beta * du/dn = x^2 + 1
        Robin     (top,    y = 1):  u + beta * du/dn = x^2 + 2 + 2 * beta

    Exact analytical solution:
        u(x, y) = x^2 + y^2 + 1

Author:
    Mateus Mitsuo Goto Dakuzaku (https://github.com/MateusMitsuo)

Attribution & References:
    - Adapted from the official DeepXDE 1D Poisson (Dirichlet-Robin) example:
      https://deepxde.readthedocs.io/en/latest/demos/pinn_forward/poisson.1d.dirichletrobin.html
    - DeepXDE library (LGPL-2.1 license):
      https://github.com/lululxvi/deepxde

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
"""

import os
import deepxde as dde
import numpy as np
import torch

####################################################################
#                             Geometry
####################################################################
x_min, y_min = 0.0, 0.0
x_max, y_max = 1.0, 1.0
geom = dde.geometry.Rectangle([x_min, y_min], [x_max, y_max])  # (bottom-left, top-right)


# PDE residual from the 2D Poisson equation: du_xx + du_yy - 4 = 0
def pde(x, u):  # x: (x, y) coordinates; u: predicted solution u(x, y)
    du_xx = dde.grad.hessian(u, x, i=0, j=0)
    du_yy = dde.grad.hessian(u, x, i=1, j=1)
    return du_xx + du_yy - 4.0


####################################################################
#                        Boundary Conditions
####################################################################

# =====   Boundary locations   =====
def boundary_left(x, on_boundary):
    return on_boundary and dde.utils.isclose(x[0], x_min)


def boundary_right(x, on_boundary):
    return on_boundary and dde.utils.isclose(x[0], x_max)


def boundary_bottom(x, on_boundary):
    return on_boundary and dde.utils.isclose(x[1], y_min)


def boundary_top(x, on_boundary):
    return on_boundary and dde.utils.isclose(x[1], y_max)


# =====   Exact analytical solution   =====
def exact_solution(x):
    return x[:, 0:1] ** 2 + x[:, 1:2] ** 2 + 1.0  # u(x, y) = x^2 + y^2 + 1


# =====   Assign boundary conditions   =====
# Dirichlet BC on left boundary (x = 0): u(0, y) = y^2 + 1
bc_left = dde.icbc.DirichletBC(geom, exact_solution, boundary_left)

# Robin BCs: DeepXDE enforces du/dn = f(x, u)
# Standard form: u + beta * du/dn = g(x, y)  =>  du/dn = (g - u) / beta
beta = 1.0
bc_right = dde.icbc.RobinBC(
    geom,
    lambda X, u: (torch.as_tensor(X[:, 1:2] ** 2 + 2.0 + 2.0 * beta, dtype=u.dtype, device=u.device) - u) / beta,
    boundary_right,
)
bc_bottom = dde.icbc.RobinBC(
    geom,
    lambda X, u: (torch.as_tensor(X[:, 0:1] ** 2 + 1.0, dtype=u.dtype, device=u.device) - u) / beta,
    boundary_bottom,
)
bc_top = dde.icbc.RobinBC(
    geom,
    lambda X, u: (torch.as_tensor(X[:, 0:1] ** 2 + 2.0 + 2.0 * beta, dtype=u.dtype, device=u.device) - u) / beta,
    boundary_top,
)

####################################################################
#                           PDE Problem
####################################################################
num_domain   = 500  # Number of residual training points inside the domain
num_boundary = 500  # Number of training points on the boundary
num_test     = 100  # Number of test points inside the domain

# Exclude domain corners where the outward normal is not unique (required for clean Robin BCs)
vertices = np.array(
    [
        [x_min, y_min],
        [x_max, y_min],
        [x_max, y_max],
        [x_min, y_max],
    ]
)


data = dde.data.PDE(
    geom,
    pde,
    [bc_left, bc_right, bc_bottom, bc_top],
    num_domain,
    num_boundary,
    exclusions=vertices,    #Excluded corners
    solution=exact_solution,
    num_test=num_test,
)

####################################################################
#                          Neural Network
####################################################################
hidden_layers 	 = 3
width_nn 	 = 50
domain_dimension = 2
output_dimension = 1
layer_size 	 = [domain_dimension] + [width_nn] * hidden_layers + [output_dimension]
activation 	 = "tanh"
initializer 	 = "Glorot uniform"

net = dde.nn.FNN(layer_size, activation, initializer)

# Compile model
model = dde.Model(data, net)
model.compile("adam", lr=0.001, metrics=["l2 relative error"])

####################################################################
#                             Training
####################################################################
losshistory, train_state = model.train(iterations=10000)

# Save training logs and loss/test data
output_path = os.path.join("data")
os.makedirs(output_path, exist_ok=True)
dde.saveplot(losshistory, train_state, issave=True, isplot=True, output_dir=output_path)

####################################################################
#                      Save Grid Prediction
####################################################################
# Build uniform evaluation grid
x_lin = np.linspace(x_min, x_max, 100)
y_lin = np.linspace(y_min, y_max, 100)
X_mesh, Y_mesh = np.meshgrid(x_lin, y_lin)

# Flatten grid into a list of 2D coordinates (N, 2)
X_flat = np.vstack((np.ravel(X_mesh), np.ravel(Y_mesh))).T

# Predict solution u(x, y) over the grid
u_pred = model.predict(X_flat)

# Save coordinates and predicted values
solution_file = os.path.join(output_path, "solution_2d.dat")
np.savetxt(solution_file, np.hstack((X_flat, u_pred)))
print(f"Training finished! Grid predictions saved to '{solution_file}'.")
