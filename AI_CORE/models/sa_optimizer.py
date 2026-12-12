"""
Classical QUBO Solver via Simulated Annealing
==============================================

Solves the identical asset-selection QUBO as QAOA:
    minimize  z^T Q z
    subject to  sum(z) == target_k,  z[i] in {0, 1}

The QUBO matrix Q is built by the shared build_qubo_matrix() from qaoa_optimizer.
Simulated Annealing explores the binary search space by swapping one selected
asset for one unselected asset at each step, preserving cardinality throughout.
"""

import numpy as np
from models.qaoa_optimizer import build_qubo_matrix


def sa_select_assets(
    predicted_returns,
    cov_matrix,
    target_k=8,
    risk_aversion=0.5,
    penalty_strength=None,
    T_init=1.0,
    cooling_rate=0.995,
    n_iter=5000,
    random_seed=None,
):
    """
    Select assets by solving the QUBO with Simulated Annealing.

    Parameters mirror qaoa_select_assets so the two pipelines are drop-in
    replaceable at the call site.

    Returns
    -------
    selection : np.ndarray shape (n,)  — binary float array (1.0 = selected)
    selected_indices : list[int]
    best_cost : float  — final QUBO energy (lower is better)
    """
    rng = np.random.default_rng(random_seed)
    n = len(predicted_returns)
    target_k = min(target_k, n)

    Q = build_qubo_matrix(
        predicted_returns, cov_matrix, risk_aversion, target_k, penalty_strength
    )

    # Initial state: exactly target_k ones chosen uniformly at random
    z = np.zeros(n, dtype=int)
    z[rng.choice(n, target_k, replace=False)] = 1

    def qubo_cost(z):
        return float(z @ Q @ z)

    current_cost = qubo_cost(z)
    best_z = z.copy()
    best_cost = current_cost
    T = T_init

    for _ in range(n_iter):
        ones = np.where(z == 1)[0]
        zeros = np.where(z == 0)[0]
        if len(zeros) == 0:
            break

        # Neighbour: swap one selected asset with one unselected
        i = int(rng.choice(ones))
        j = int(rng.choice(zeros))
        z[i], z[j] = 0, 1
        new_cost = qubo_cost(z)
        delta = new_cost - current_cost

        if delta < 0 or rng.random() < np.exp(-delta / max(T, 1e-10)):
            current_cost = new_cost
            if new_cost < best_cost:
                best_z = z.copy()
                best_cost = new_cost
        else:
            z[i], z[j] = 1, 0  # revert

        T *= cooling_rate

    selected_indices = [int(i) for i in np.where(best_z == 1)[0]]
    return best_z.astype(float), selected_indices, best_cost
