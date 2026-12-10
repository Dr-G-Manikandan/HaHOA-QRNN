from typing import Callable, Tuple
import numpy as np


def harmonic_series_component(t_step: int, n_harmonics: int = 2) -> float:
    """
    Discrete harmonic component for n=2, m=1:
      a0 = 0.5 * (x_{t-1} + x_t),  a1 = x_t - x_{t-1},  b1 = 0
    Evaluated cleanly with an explicit step index to avoid zero-division instability.
    """
    k = max(1, int(t_step))
    cos_term = np.cos(np.pi * k / max(1, n_harmonics))
    sin_term = np.sin(np.pi * k / max(1, n_harmonics))
    return float(0.5 * cos_term + 0.25 * sin_term)


def hahoa_step_update(
    current_pos: np.ndarray,
    best_pos: np.ndarray,
    iteration: int,
    max_iter: int,
    rng: np.random.Generator,
) -> np.ndarray:
    """
    Combines Hiking Optimization Algorithm (HOA)-style slope/velocity scaling
    with harmonic perturbation to balance exploration and exploitation.
    """
    progress = iteration / max(1, max_iter)
    # Hiking slope & velocity factor (analogous to Tobler/HOA step scaling)
    slope_factor = np.exp(-2.0 * progress)
    hiking_speed = 6.0 * np.exp(-3.5 * np.abs(slope_factor - 0.25))
    alpha = rng.uniform(0.1, 1.0, size=current_pos.shape)
    beta = rng.uniform(0.1, 1.0, size=current_pos.shape)
    gamma = 0.15 * (hiking_speed / 6.0)

    hoa_delta = gamma * (best_pos - alpha * beta)
    harmonic_wave = harmonic_series_component(iteration + 1, n_harmonics=2)
    harmonic_delta = 0.25 * harmonic_wave * (best_pos - current_pos)

    return current_pos + hoa_delta + harmonic_delta


def optimize_with_hahoa(
    objective_fn: Callable[[np.ndarray], float],
    dim: int,
    bounds: Tuple[float, float],
    pop_size: int = 12,
    max_iter: int = 15,
    seed: int = 42,
) -> Tuple[np.ndarray, float]:
    """Minimizes objective_fn over `dim` variables within `bounds` using HaHOA."""
    rng = np.random.default_rng(seed)
    low, high = bounds

    population = rng.uniform(low, high, size=(pop_size, dim))
    fitness = np.array([objective_fn(ind) for ind in population], dtype=np.float64)

    best_idx = int(np.argmin(fitness))
    best_pos = population[best_idx].copy()
    best_fitness = float(fitness[best_idx])

    for it in range(1, max_iter + 1):
        for i in range(pop_size):
            candidate = hahoa_step_update(
                current_pos=population[i],
                best_pos=best_pos,
                iteration=it,
                max_iter=max_iter,
                rng=rng,
            )
            candidate = np.clip(candidate, low, high)
            cand_fit = float(objective_fn(candidate))

            if cand_fit < fitness[i]:
                population[i] = candidate
                fitness[i] = cand_fit

            if cand_fit < best_fitness:
                best_fitness = cand_fit
                best_pos = candidate.copy()

    return best_pos, best_fitness