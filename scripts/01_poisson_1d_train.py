import deepxde as dde
import numpy as np
import torch
import os

'''
Poisson 1D Solver using PINNs: with dirichlet and Robin boundary condition
Adapted from the official DeepXDE example (https://deepxde.readthedocs.io/en/latest/demos/pinn_forward/poisson.1d.dirichletrobin.html)
Modified by: Mateus Mitsuo Goto Dakuzaku for education/research purposes.
'''

# Geometry
geom = dde.geometry.Interval(-1,1)

# PDE residual from Poisson equation
def pde(x,u): #x: x-coodinate; u: output solution u(x)
    du_xx = dde.grad.hessian(u,x)
    return du_xx - 2

####################################################################
#                         Boundary Conditions
####################################################################

#=====   Boundary locations   =====
# Right boundary
def boundary_r(x, on_boundary):
    return on_boundary and dde.utils.isclose(x[0],1)

# Left boundary
def boundary_l(x, on_boundary):
    return on_boundary and dde.utils.isclose(x[0],-1)


#=====   Function solution on Dirichlet Boundary condition   =====
def func(x):
    return (x+1) ** 2

#=====   Inserting Boundary conditions   =====
# Dirichlet Boundary condition
bc_l = dde.icbc.DirichletBC(geom, func, boundary_l)

# Robin Boundary condition
bc_r = dde.icbc.RobinBC(geom, lambda X, u: u, boundary_r)

####################################################################
#                            PDE PROBLEM
####################################################################
trps_domain     = 16
trps_boundary   = 2
num_test        = 100

#func is the solution function, but we can ignore if we don't have a reference solution
data = dde.data.PDE(geom, pde, [bc_l, bc_r], trps_domain, trps_boundary, solution=func, num_test=num_test)

####################################################################
#                           Neural Network 
####################################################################
hidden_layers   = 3
width_nn        = 50

layer_size  = [1] + [width_nn] * hidden_layers + [1]
activation = "tanh"
initializer = "Glorot uniform"
net         = dde.nn.FNN(layer_size, activation, initializer)

# Model
model   = dde.Model(data, net)
model.compile("adam", lr=0.001, metrics=["l2 relative error"])

####################################################################
#                          Training 
####################################################################
losshistory, train_state = model.train(iterations=10000)

# Saving
output_path = os.path.join("data")
os.makedirs(output_path, exist_ok=True)
dde.saveplot(losshistory, train_state, issave=True, isplot=True, output_dir=output_path)
#dde.saveplot(losshistory, train_state, issave=True, isplot=True)
