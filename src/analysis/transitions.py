"""
Sleep stage transition analysis.

This module defines utilities for computing sleep stage transition matrices
from hypnogram data. Transition matrices quantify sleep stability and
fragmentation by measuring how frequently sleep stages change over time.

Primary use (Sprint 3):
- Per-night transition matrix for sleep quality interpretation

Extension (later sprints):
- Population-level transition baselines
"""

from typing import Dict, Tuple
import numpy as np

# Default stage encoding (should match upstream conventions)
WAKE = 0


def transition_matrix(
    stages: np.ndarray,
    normalize: bool = True,
) -> np.ndarray:
    """
    Compute a sleep stage transition matrix for a single night.

    Parameters
    ----------
    stages : np.ndarray
        1D array of sleep stage labels per epoch
        (e.g., Wake=0, N1=1, N2=2, N3=3, REM=4)
    normalize : bool, default=True
        If True, normalize rows to sum to 1 (transition probabilities).
        If False, return raw transition counts.

    Returns
    -------
    T : np.ndarray
        (N x N) transition matrix where:
        T[i, j] = number (or probability) of transitions from stage i -> j
    """

    stages = np.asarray(stages).astype(int)

    if stages.ndim != 1:
        raise ValueError("stages must be a 1D array")

    n_states = int(np.max(stages)) + 1
    T = np.zeros((n_states, n_states), dtype=float)

    for i in range(1, len(stages)):
        prev_state = stages[i - 1]
        curr_state = stages[i]
        # Negative labels mark unscored epochs; they are not a stage
        if prev_state < 0 or curr_state < 0:
            continue
        T[prev_state, curr_state] += 1

    if normalize:
        row_sums = T.sum(axis=1, keepdims=True)
        # Avoid division by zero for states that never occur
        T = np.divide(T, row_sums, out=np.zeros_like(T), where=row_sums > 0)

    return T


def transition_stability_metrics(
    T: np.ndarray,
    wake_state: int = WAKE,
) -> Dict[str, float]:
    """
    Derive interpretable stability metrics from a transition matrix.

    Parameters
    ----------
    T : np.ndarray
        Normalized transition matrix (probabilities)
    wake_state : int, default=0
        Index corresponding to Wake stage

    Returns
    -------
    metrics : dict
        Dictionary containing stability-related metrics:
        - mean_self_transition_prob
        - wake_intrusion_prob
        - rem_to_wake_prob (if REM exists)
    """

    if T.ndim != 2 or T.shape[0] != T.shape[1]:
        raise ValueError("T must be a square matrix")

    n_states = T.shape[0]

    # Self-transition probability (diagonal)
    self_probs = np.diag(T)
    mean_self_transition_prob = float(np.nanmean(self_probs))

    # Probability of transitioning into wake from any sleep stage
    wake_intrusion_probs = []
    for i in range(n_states):
        if i != wake_state:
            wake_intrusion_probs.append(T[i, wake_state])

    wake_intrusion_prob = float(np.nanmean(wake_intrusion_probs))

    # REM -> Wake (if REM exists, conventionally highest label)
    rem_to_wake_prob = np.nan
    rem_state = n_states - 1
    if rem_state != wake_state and rem_state < n_states:
        rem_to_wake_prob = float(T[rem_state, wake_state])

    return {
        "mean_self_transition_prob": mean_self_transition_prob,
        "wake_intrusion_prob": wake_intrusion_prob,
        "rem_to_wake_prob": rem_to_wake_prob,
    }


def population_transition_matrix(
    list_of_stage_sequences: Tuple[np.ndarray, ...],
    normalize: bool = True,
) -> np.ndarray:
    """
    Compute a population-level transition matrix across multiple nights.

    This function is NOT required for Sprint 3 but is provided to support
    future baseline modeling and comparative analysis.

    Parameters
    ----------
    list_of_stage_sequences : tuple of np.ndarray
        Each element is a 1D array of sleep stages for one night
    normalize : bool, default=True
        If True, normalize rows to sum to 1

    Returns
    -------
    T_pop : np.ndarray
        Population-level transition matrix
    """

    if len(list_of_stage_sequences) == 0:
        raise ValueError("No stage sequences provided")

    max_state = 0
    for seq in list_of_stage_sequences:
        max_state = max(max_state, int(np.max(seq)))

    n_states = max_state + 1
    T_pop = np.zeros((n_states, n_states), dtype=float)

    for stages in list_of_stage_sequences:
        stages = np.asarray(stages).astype(int)
        for i in range(1, len(stages)):
            if stages[i - 1] < 0 or stages[i] < 0:
                continue
            T_pop[stages[i - 1], stages[i]] += 1

    if normalize:
        row_sums = T_pop.sum(axis=1, keepdims=True)
        T_pop = np.divide(T_pop, row_sums, out=np.zeros_like(T_pop), where=row_sums > 0)

    return T_pop
