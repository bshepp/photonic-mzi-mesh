"""Gradients. finite_diff_grad is the ground truth; offline_grad (adjoint) and
insitu_grad (quadrature interference) are validated against it."""
import numpy as np
import mesh


def finite_diff_grad(network, loss_fn, h=1e-6):
    """Finite-difference gradient wrt packed parameters (central differences)."""
    vec, meta = mesh.pack(network)
    g = np.zeros_like(vec)
    for i in range(vec.size):
        vp = vec.copy(); vp[i] += h
        vm = vec.copy(); vm[i] -= h
        lp = loss_fn(mesh.unpack(vp, meta))
        lm = loss_fn(mesh.unpack(vm, meta))
        g[i] = (lp - lm) / (2 * h)
    return g
