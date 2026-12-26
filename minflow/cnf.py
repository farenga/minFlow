import math
import torch as th
from torch import nn
from torch.func import vmap, jacrev

from torchdiffeq import odeint

from .utils import broadcast

class CNF(nn.Module):
    '''
    Continuous Normalizing Flow (CNF) model.

    args:
    velocity_field: a neural network that takes (t, x) and outputs v(t, x) (e.g. MLP or UNet)

    '''
    def __init__(self, velocity_field: nn.Module):
        super().__init__()
        self.velocity_field = velocity_field

    def forward(self, x0, t_grid, method='euler'):
        return odeint(self.velocity_field, x0, t_grid, method=method) #  (len(t_grid), batch, d)
    
    @th.no_grad()
    def sample(self, n_samples, n_steps=100, method='euler', only_last=True):
        device = next(self.parameters()).device
        x0 = th.randn((n_samples, *self.velocity_field.input_dim), device=device)
        t_grid = th.linspace(0, 1, n_steps + 1, device=device)
        x = self.forward(x0, t_grid, method=method)
        return x[-1] if only_last else x

    def velocity_divergence(self, t, x):
        # returns the velocity field v(t, x) and its divergence div v(t, x)
        vt = lambda x_ : self.velocity_field(t[None], x_)
        J = vmap(jacrev(vt))(x)
        return self.velocity_field(t, x), J.diagonal(dim1=-2, dim2=-1).sum(-1)

    def backward_ode_field(self, t, y):
        # augmented state y = (u, w), dy/dt = [v(t, u), -div v(t, u)], u(1) = x, w(1) = 0,
        u, _ = y
        v, div = self.velocity_divergence(t, u)
        return v, -div

    def solve_backward_ode(self, x1, n_steps=200, method='euler'):
        # solve the backward ODE from t=1 to t=0, starting from x1 at t=1
        # w is the auxiliary variable that accumulates the log-density change along the flow, starting from w(1) = 0
        t_grid = th.linspace(1, 0, n_steps + 1, device=x1.device)   # decreasing: backward in time
        w1 = th.zeros(x1.shape[0], device=x1.device)
        u, w = odeint(self.backward_ode_field, (x1, w1), t_grid, method=method)
        return u[-1], w[-1]

    def log_prob(self, x, n_steps=200, method='euler'):
        input_dim = math.prod(x.shape[1:])
        z, w0 = self.solve_backward_ode(x, n_steps=n_steps, method=method)
        log_rho_z = -0.5 * (z ** 2).sum(-1) - 0.5 * input_dim * math.log(2 * math.pi)
        return log_rho_z - w0

    def flow_matching_loss(self, x1):
        x0 = th.randn_like(x1)
        t = th.rand(x1.shape[0], device=x1.device)
        t = broadcast(t, x1, first=False)
        xt = (1 - t) * x0 + t * x1
        v = x1 - x0
        v_hat = self.velocity_field(t, xt)
        return (v - v_hat).pow(2).mean()

    def maximum_likelihood_loss(self, x1):
        return -self.log_prob(x1).mean()



class MLP(nn.Module):
    '''
    Simple MLP for velocity field.
    '''
    def __init__(self, input_dim=2, hidden_dim=64, depth=2):
        super().__init__()
        self.input_dim = (input_dim,)
        layers = [nn.Linear(input_dim + 1, hidden_dim), nn.SiLU()]
        for _ in range(depth - 1):
            layers.append(nn.Linear(hidden_dim, hidden_dim))
            layers.append(nn.SiLU())
        layers.append(nn.Linear(hidden_dim, input_dim))
        self.net = nn.Sequential(*layers)

    def forward(self, t, x):
        if t.ndim < x.ndim:
            t = broadcast(t, x, first=True).repeat_interleave(x.shape[0], dim=0)
        return self.net(th.cat([x, t], dim=-1))