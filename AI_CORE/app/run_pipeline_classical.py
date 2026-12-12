"""
5-Stage Classical Portfolio Pipeline (No QAOA)
===============================================

Identical to run_pipeline.py in every stage EXCEPT Stage 4, which uses
Simulated Annealing to solve the same QUBO problem classically instead of
the Qiskit quantum circuit. The walk-forward backtest is shared.
"""

import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from app.run_pipeline import run_pipeline, _sa_select  # noqa: F401  (_sa_select kept for callers)


def run_classical_pipeline(
    principal_amount: float = 100000,
    risk_tolerance: str = "medium",
    time_frame: int = 3,
    expected_return: float = None,
    price_df=None,
    regime_proxy_series=None,
    regime_detector=None,
):
    """Pipeline with Simulated Annealing asset selection (Stage 4)."""
    return run_pipeline(principal_amount, risk_tolerance, time_frame, expected_return,
                        price_df, regime_proxy_series, selector="sa", regime_detector=regime_detector)
