from typing import Dict, List, Tuple
import numpy as np
from data_loader import BEHAVIOR_CLASSES
from hahoa_optimizer import optimize_with_hahoa


def build_vanet_topology(
    predicted_behaviors: np.ndarray,
    num_vehicles: int = 25,
    area_size: float = 500.0,
    comm_range: float = 220.0,
    seed: int = 42,
) -> Dict[str, object]:
    """
    Creates simulated VANET nodes with positions, speeds, and predicted driving statuses
    transmitted by neighboring vehicles.
    """
    rng = np.random.default_rng(seed)
    positions = rng.uniform(0.0, area_size, size=(num_vehicles, 2))
    speeds = rng.uniform(8.0, 28.0, size=num_vehicles)

    # Attach predicted driving status from QRNN to each simulated vehicle
    status_indices = predicted_behaviors[:num_vehicles]
    if len(status_indices) < num_vehicles:
        pad = rng.integers(0, len(BEHAVIOR_CLASSES), size=num_vehicles - len(status_indices))
        status_indices = np.concatenate([status_indices, pad])

    statuses = [BEHAVIOR_CLASSES[int(idx) % len(BEHAVIOR_CLASSES)] for idx in status_indices]

    # Pairwise distance & link delay matrix
    diff = positions[:, None, :] - positions[None, :, :]
    dist_matrix = np.linalg.norm(diff, axis=-1)
    # Base link delay in milliseconds proportional to distance + slight status risk factor
    risk_penalty = np.array([
        1.25 if st in ("sudden_break", "sudden_left_turn", "sudden_right_turn") else 1.0
        for st in statuses
    ])
    delay_matrix = (dist_matrix / max(1.0, comm_range)) * 12.0 * risk_penalty[None, :]

    return {
        "num_vehicles": num_vehicles,
        "positions": positions,
        "speeds": speeds,
        "comm_range": comm_range,
        "status_indices": status_indices,
        "statuses": statuses,
        "dist_matrix": dist_matrix,
        "delay_matrix": delay_matrix,
    }


def _decode_route(
    continuous_vec: np.ndarray,
    source: int,
    destination: int,
    num_vehicles: int,
) -> List[int]:
    """
    Maps a 1 x n continuous HaHOA vector into a candidate vehicle-index route
    starting at `source` and ending at `destination`.
    """
    order = np.argsort(continuous_vec)
    intermediates = [int(node) for node in order if int(node) not in (source, destination)]
    # Keep up to 4 intermediate hops for realistic multi-hop VANET routing
    route = [source] + intermediates[:4] + [destination]
    return route


def evaluate_route_metrics(
    route: List[int],
    dist_matrix: np.ndarray,
    delay_matrix: np.ndarray,
    comm_range: float,
    packet_size_bits: float = 8192.0,
) -> Dict[str, float]:
    """
    Computes routing metrics along a multi-hop vehicle path:
      - Distance (meters)
      - Delay (ms)
      - Latency (seconds)
      - Throughput (Mbps)
      - PDR (fraction in [0, 1])
    """
    total_distance = 0.0
    total_delay_ms = 0.0
    valid_links = 0
    total_links = max(1, len(route) - 1)

    for u, v in zip(route[:-1], route[1:]):
        d_uv = float(dist_matrix[u, v])
        delay_uv = float(delay_matrix[u, v])
        if d_uv <= comm_range:
            valid_links += 1
            total_distance += d_uv
            total_delay_ms += delay_uv
        else:
            # Penalize out-of-range hops while still accounting for distance/delay
            total_distance += d_uv * 1.5
            total_delay_ms += delay_uv + 25.0

    pdr = valid_links / total_links
    latency_sec = total_delay_ms / 1000.0
    effective_time_sec = max(1e-4, latency_sec)
    throughput_mbps = (packet_size_bits * pdr) / (effective_time_sec * 1e6)

    return {
        "Distance": total_distance,
        "Delay": total_delay_ms,
        "Latency": latency_sec,
        "Throughput": throughput_mbps,
        "PDR": pdr,
    }


def run_hahoa_vanet_routing(
    vanet_graph: Dict[str, object],
    num_flows: int = 10,
    seed: int = 42,
) -> Dict[str, float]:
    """
    Uses HaHOA with solution encoding (1 x n node index vector) and fitness function
    combining distance and path-length / delay factors across VANET flows.
    """
    n = int(vanet_graph["num_vehicles"])
    dist_matrix = vanet_graph["dist_matrix"]
    delay_matrix = vanet_graph["delay_matrix"]
    comm_range = float(vanet_graph["comm_range"])
    max_dist = max(1.0, float(np.max(dist_matrix)))

    rng = np.random.default_rng(seed)
    flow_metrics: List[Dict[str, float]] = []

    for f in range(num_flows):
        src, dst = rng.choice(n, size=2, replace=False)

        def route_fitness(vec: np.ndarray) -> float:
            route = _decode_route(vec, int(src), int(dst), n)
            m = evaluate_route_metrics(route, dist_matrix, delay_matrix, comm_range)
            norm_dist = m["Distance"] / max_dist
            path_len_ratio = len(route) / max(1, n)
            norm_delay = m["Delay"] / 100.0
            # Minimize combined distance, path-length ratio, and delay
            return float(0.4 * norm_dist + 0.2 * path_len_ratio + 0.4 * norm_delay)

        best_vec, _ = optimize_with_hahoa(
            objective_fn=route_fitness,
            dim=n,
            bounds=(0.0, float(n)),
            pop_size=10,
            max_iter=12,
            seed=seed + f,
        )
        best_route = _decode_route(best_vec, int(src), int(dst), n)
        metrics = evaluate_route_metrics(best_route, dist_matrix, delay_matrix, comm_range)
        flow_metrics.append(metrics)

    return {
        "Delay": float(np.mean([m["Delay"] for m in flow_metrics])),
        "Distance": float(np.mean([m["Distance"] for m in flow_metrics])),
        "Throughput": float(np.mean([m["Throughput"] for m in flow_metrics])),
        "Latency": float(np.mean([m["Latency"] for m in flow_metrics])),
        "PDR": float(np.mean([m["PDR"] for m in flow_metrics])),
    }