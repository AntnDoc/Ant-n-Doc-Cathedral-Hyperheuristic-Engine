Cathedral Hyperheuristic Engine

# Cathedral Hyperheuristic Engine (CHE)
# Every run is captured as lineage evidence.

import math
import random
import time
import multiprocessing as mp
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Tuple

# ===== Problem interface =====
@dataclass
class ProblemSpec:
    seed: int
    init_state_fn: Callable[[int], Any]
    fitness_fn: Callable[[Any], float]     # lower is better
    neighbors_fn: Callable[[Any, int], List[Any]]
    is_feasible_fn: Callable[[Any], bool]

# ===== Heuristic runners =====
def heuristic_greedy(state, fitness_fn, neighbors_fn, budget_ms, seed):
    random.seed(seed)
    start = time.time()
    best = state
    best_f = fitness_fn(best)
    steps = 0
    while (time.time() - start) * 1000 < budget_ms:
        nbrs = neighbors_fn(best, seed + steps)
        improved = False
        for n in nbrs:
            f = fitness_fn(n)
            if f < best_f:
                best, best_f = n, f
                improved = True
        if not improved:
            # jitter: pick a random neighbor to escape plateaus
            if nbrs:
                cand = random.choice(nbrs)
                f = fitness_fn(cand)
                if f < best_f:
                    best, best_f = cand, f
        steps += 1
    return best, best_f, steps

def heuristic_sa(state, fitness_fn, neighbors_fn, budget_ms, seed):
    random.seed(seed)
    start = time.time()
    current = state
    current_f = fitness_fn(current)
    best, best_f = current, current_f
    steps = 0
    # adaptive schedule from observed variance
    T = 1.0
    while (time.time() - start) * 1000 < budget_ms:
        nbrs = neighbors_fn(current, seed + steps)
        if not nbrs:
            break
        cand = random.choice(nbrs)
        cand_f = fitness_fn(cand)
        delta = cand_f - current_f
        if delta < 0 or math.exp(-delta / max(1e-9, T)) > random.random():
            current, current_f = cand, cand_f
            if cand_f < best_f:
                best, best_f = cand, cand_f
        # cooling with micro-reset
        steps += 1
        if steps % 100 == 0:
            T *= 0.85
            if steps % 500 == 0:
                T = max(0.1, T)  # avoid freezing
    return best, best_f, steps

def heuristic_tabu(state, fitness_fn, neighbors_fn, budget_ms, seed, tabu_size=64):
    random.seed(seed)
    start = time.time()
    current = state
    current_f = fitness_fn(current)
    best, best_f = current, current_f
    tabu = []
    steps = 0
    while (time.time() - start) * 1000 < budget_ms:
        nbrs = neighbors_fn(current, seed + steps)
        scored = []
        for n in nbrs:
            if n in tabu:
                continue
            scored.append((fitness_fn(n), n))
        if not scored:
            # escape via random neighbor
            if nbrs:
                cand = random.choice(nbrs)
                f = fitness_fn(cand)
                current, current_f = cand, f
        else:
            scored.sort(key=lambda x: x[0])
            cand_f, cand = scored[0]
            current, current_f = cand, cand_f
            if cand_f < best_f:
                best, best_f = cand, cand_f
        tabu.append(current)
        if len(tabu) > tabu_size:
            tabu.pop(0)
        steps += 1
    return best, best_f, steps

# ===== Meta-learning bias (lightweight) =====
def structural_features(state) -> Dict[str, float]:
    # Example: feature probes (replace with problem-specific logic)
    # Keep this cheap: O(n) or better
    if isinstance(state, list):
        return {
            "size": len(state),
            "spread": (max(state) - min(state)) if state else 0.0,
            "sortedness": sum(1 for i in range(len(state)-1) if state[i] <= state[i+1]) / max(1, len(state)-1)
        }
    return {"hashmod": hash(str(state)) % 1000}

def bias_weighting(features: Dict[str, float]) -> Dict[str, float]:
    # Map features to heuristic preferences; normalized weights
    # Example logic: higher spread => SA gets more budget; high sortedness => greedy gets more
    w_g = 0.4 + 0.4 * features.get("sortedness", 0.0)
    w_sa = 0.4 + 0.4 * (features.get("spread", 0.0) / (features.get("size", 1) + 1e-9))
    w_tabu = 0.4 + 0.2 * (features.get("size", 1) / (features.get("spread", 1) + 1e-9))
    total = w_g + w_sa + w_tabu
    return {
        "greedy": w_g / total,
        "sa": w_sa / total,
        "tabu": w_tabu / total,
    }

# ===== Racing scheduler =====
@dataclass
class HeuristicConfig:
    name: str
    fn: Callable[..., Tuple[Any, float, int]]
    base_budget_ms: int

@dataclass
class RunRecord:
    name: str
    seed: int
    best_f: float
    steps: int
    elapsed_ms: int

@dataclass
class EngineResult:
    best_state: Any
    best_f: float
    lineage: List[RunRecord] = field(default_factory=list)

def _run_heuristic(cfg: HeuristicConfig, state, fitness_fn, neighbors_fn, slice_ms, seed) -> RunRecord:
    t0 = time.time()
    if cfg.name == "tabu":
        _, f, steps = cfg.fn(state, fitness_fn, neighbors_fn, slice_ms, seed, tabu_size=64)
    else:
        _, f, steps = cfg.fn(state, fitness_fn, neighbors_fn, slice_ms, seed)
    dt = int((time.time() - t0) * 1000)
    return RunRecord(name=cfg.name, seed=seed, best_f=f, steps=steps, elapsed_ms=dt)

def cathedral_hyperheuristic(problem: ProblemSpec,
                             time_budget_ms: int = 10_000,
                             slice_ms: int = 750,
                             parallelism: int = max(1, mp.cpu_count() // 2)) -> EngineResult:
    random.seed(problem.seed)
    init_state = problem.init_state_fn(problem.seed)
    assert problem.is_feasible_fn(init_state), "Initial state infeasible."

    features = structural_features(init_state)
    weights = bias_weighting(features)

    configs = [
        HeuristicConfig("greedy", heuristic_greedy, slice_ms),
        HeuristicConfig("sa", heuristic_sa, slice_ms),
        HeuristicConfig("tabu", heuristic_tabu, slice_ms),
    ]

    alloc = lambda name: max(250, int(weights[name] * slice_ms))
    best_state = init_state
    best_f = problem.fitness_fn(best_state)

    lineage: List[RunRecord] = []
    remaining = time_budget_ms

    # multiprocessing pool
    with mp.Pool(processes=parallelism) as pool:
        round_id = 0
        while remaining > 0:
            round_id += 1
            jobs = []
            for cfg in configs:
                budget = alloc(cfg.name)
                seed = problem.seed + round_id * 1337 + hash(cfg.name) % 10000
                jobs.append(pool.apply_async(
                    _run_heuristic,
                    (cfg, best_state, problem.fitness_fn, problem.neighbors_fn, budget, seed)
                ))
            results = [j.get() for j in jobs]
            lineage.extend(results)

            # pick winner(s)
            results.sort(key=lambda r: r.best_f)
            winner = results[0]
            if winner.best_f < best_f:
                # Commit improvement
                # NOTE: we don't know the exact winner state here in this minimal example;
                # in practice, track states per run. For demonstration, we re-run briefly to capture the state.
                # Lightweight capture:
                state_capture_budget = 200
                if winner.name == "tabu":
                    cand_state, cand_f, _ = heuristic_tabu(best_state, problem.fitness_fn, problem.neighbors_fn, state_capture_budget, winner.seed, tabu_size=64)
                elif winner.name == "sa":
                    cand_state, cand_f, _ = heuristic_sa(best_state, problem.fitness_fn, problem.neighbors_fn, state_capture_budget, winner.seed)
                else:
                    cand_state, cand_f, _ = heuristic_greedy(best_state, problem.fitness_fn, problem.neighbors_fn, state_capture_budget, winner.seed)
                if cand_f <= winner.best_f:
                    best_state, best_f = cand_state, cand_f
                else:
                    best_f = winner.best_f  # record improvement even if capture deviates

            # reweight by empirical improvement rate
            # Use last K records per heuristic
            K = 5
            perf: Dict[str, List[RunRecord]] = {"greedy": [], "sa": [], "tabu": []}
            for rec in lineage[-(3*K):]:
                perf[rec.name].append(rec)
            def rate(lst):
                if not lst:
                    return 0.0
                gains = [lst[i].best_f - lst[i+1].best_f for i in range(len(lst)-1)]
                gains = [g for g in gains if g > 0]
                return sum(gains) / max(1, len(gains))
            adj = {
                "greedy": 0.5 * weights["greedy"] + 0.5 * max(1e-9, rate(perf["greedy"])),
                "sa": 0.5 * weights["sa"] + 0.5 * max(1e-9, rate(perf["sa"])),
                "tabu": 0.5 * weights["tabu"] + 0.5 * max(1e-9, rate(perf["tabu"])),
            }
            s = sum(adj.values())
            weights = {k: v / s for k, v in adj.items()}

            remaining -= sum(r.elapsed_ms for r in results)
            if remaining <= 0:
                break

    return EngineResult(best_state=best_state, best_f=best_f, lineage=lineage)

# ===== Example problem: Traveling Salesperson (TSP) with 2-opt neighbors =====
def tsp_distance(order: List[int], coords: List[Tuple[float, float]]) -> float:
    d = 0.0
    for i in range(len(order)):
        x1, y1 = coords[order[i]]
        x2, y2 = coords[order[(i+1) % len(order)]]
        d += math.hypot(x2 - x1, y2 - y1)
    return d

def tsp_neighbors(order: List[int], seed: int, k=20) -> List[List[int]]:
    random.seed(seed)
    n = len(order)
    nbrs = []
    for _ in range(k):
        i, j = sorted(random.sample(range(n), 2))
        cand = order[:i] + list(reversed(order[i:j])) + order[j:]
        nbrs.append(cand)
    return nbrs

def make_tsp_spec(n=50, seed=42):
    random.seed(seed)
    coords = [(random.random(), random.random()) for _ in range(n)]
    init = list(range(n))
    random.shuffle(init)
    return ProblemSpec(
        seed=seed,
        init_state_fn=lambda s: init,
        fitness_fn=lambda order: tsp_distance(order, coords),
        neighbors_fn=lambda order, sd: tsp_neighbors(order, sd, k=30),
        is_feasible_fn=lambda order: len(order) == n and len(set(order)) == n
    )

if __name__ == "__main__":
    spec = make_tsp_spec(n=60, seed=123)
    result = cathedral_hyperheuristic(spec, time_budget_ms=8000, slice_ms=800)
    print("Best fitness:", result.best_f)
    print("Lineage records:", len(result.lineage))
    # Optional: inspect top 5 lineage improvements
    lineage_sorted = sorted(result.lineage, key=lambda r: r.best_f)[:5]
    for rec in lineage_sorted:
        print(f"{rec.name} | seed={rec.seed} | f={rec.best_f:.4f} | {rec.elapsed_ms} ms | steps={rec.steps}")

