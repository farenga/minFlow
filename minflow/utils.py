import random
import numpy as np
import torch as th

import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter
from matplotlib.collections import LineCollection


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    th.manual_seed(seed)


def broadcast(x, y, first=False):
    k = y.ndim - x.ndim
    assert k >= 0, (f"x has {x.ndim} dims, but target y has {y.ndim} dims (smaller).")
    if first:
        return x[(None,) * k]
    else:
        return x[(...,) + (None,) * k]


def plot_samples_trajectories(X, X_hat, filename='figures/plot.jpg'):
    plt.scatter(X[:, 0], X[:, 1], c='k', alpha=0.1, label='Target', s=5)
    plt.scatter(X_hat[-1, :, 0], X_hat[-1, :, 1], c='r', marker='o', label='Learned', s=5)
    for i in range(X_hat.shape[1]):
        plt.plot(X_hat[:, i, 0], X_hat[:, i, 1], c='r', alpha=0.2)
    plt.legend()
    if filename is not None:
        plt.savefig(filename, dpi=300)


def save_gif(X, X_hat, filename='figures/plot.gif'):
    n_frames = X_hat.shape[0]
    t_grid = np.linspace(0, 1, n_frames)
    trajectories = X_hat.transpose(1, 0, 2) # (n_samples, n_frames, 2)

    fig, ax = plt.subplots(figsize=(4, 4), dpi=150)
    ax.scatter(X[:, 0], X[:, 1], c='gray', alpha=0.15, s=5, linewidths=0)

    lines = LineCollection(trajectories[:, :1], colors='r', linewidths=0.5, alpha=0.3)
    ax.add_collection(lines)
    pts = ax.scatter(X_hat[0, :, 0], X_hat[0, :, 1], c='r', marker='o', s=5, linewidths=0.8, alpha=0.8)

    title = ax.set_title('')
    ax.set(xlim=(-8, 10), ylim=(-8, 10), aspect='equal')

    def update(k):
        pts.set_offsets(X_hat[k])
        lines.set_segments(trajectories[:, :k + 1]) # trajectory up to t_k
        title.set_text(rf'$t = {t_grid[k]:.2f}$')
        return pts, lines, title

    frames = list(range(n_frames)) + [n_frames - 1] * 15      # hold the final frame
    anim = FuncAnimation(fig, update, frames=frames, blit=False)
    anim.save(filename, writer=PillowWriter(fps=20))
    plt.close(fig)
    