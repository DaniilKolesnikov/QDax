#!/usr/bin/env python3
"""Hyperparameter search for MAP-Elites with TensorNEAT genomes."""

from __future__ import annotations

import argparse
import functools
import json
import os
import threading
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

import jax
import jax.numpy as jnp
import numpy as np
from tqdm import tqdm

from qdax.core.containers.mapelites_repertoire import compute_cvt_centroids
from qdax.core.map_elites import MAPElites
from qdax.core.emitters.standard_emitters import MixingEmitter
from qdax.core.neuroevolution.buffers.buffer import QDTransition
from qdax.tasks.brax.v2 import environments
from qdax.tasks.brax.v2.env_creators import scoring_function_brax_envs
from qdax.utils.metrics import default_qd_metrics

from tensorneat.common import ACT, AGG, State
from tensorneat.genome import DefaultGenome, BiasNode

try:
    import pynvml  # type: ignore

    _PNVML_AVAILABLE = True
except ImportError:  # pragma: no cover - optional dependency
    pynvml = None
    _PNVML_AVAILABLE = False


def _ensure_gpu_platform() -> None:
    """Prefer GPU execution when available."""

    preferred = os.environ.get("JAX_PLATFORM_NAME", "gpu")
    try:
        jax.config.update("jax_platform_name", preferred)
    except Exception:
        pass


class GPUUsageMonitor:
    """Collect GPU utilisation samples in a background thread."""

    def __init__(self, device_index: int = 0, interval_s: float = 0.5) -> None:
        self.device_index = device_index
        self.interval_s = interval_s
        self._samples: List[float] = []
        self._mem_samples: List[float] = []
        self._running = False
        self._thread: Optional[threading.Thread] = None
        self._handle = None

    def __enter__(self) -> "GPUUsageMonitor":
        if not _PNVML_AVAILABLE:
            return self
        if self._handle is None:
            pynvml.nvmlInit()
            self._handle = pynvml.nvmlDeviceGetHandleByIndex(self.device_index)
        self._running = True
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()
        return self

    def __exit__(self, exc_type, exc_tb, exc_val) -> None:
        if not _PNVML_AVAILABLE:
            return
        self._running = False
        if self._thread is not None:
            self._thread.join()
            self._thread = None

    def _loop(self) -> None:
        assert self._handle is not None
        while self._running:
            util = pynvml.nvmlDeviceGetUtilizationRates(self._handle)
            mem = pynvml.nvmlDeviceGetMemoryInfo(self._handle)
            self._samples.append(float(util.gpu))
            self._mem_samples.append(float(mem.used) / float(mem.total) * 100.0)
            time.sleep(self.interval_s)

    def summary(self) -> Dict[str, float]:
        if not self._samples:
            return {
                "avg_util": 0.0,
                "max_util": 0.0,
                "avg_mem": 0.0,
                "max_mem": 0.0,
            }
        return {
            "avg_util": float(np.mean(self._samples)),
            "max_util": float(np.max(self._samples)),
            "avg_mem": float(np.mean(self._mem_samples)),
            "max_mem": float(np.max(self._mem_samples)),
        }


@dataclass
class SearchConfig:
    batch_size: int
    num_centroids: int
    num_init_cvt_samples: int
    episode_length: int
    num_iterations: int
    log_period: int
    variation_percentage: float
    seed: int = 42

    @property
    def num_loops(self) -> int:
        return max(1, self.num_iterations // self.log_period)


@dataclass
class RunResult:
    config: SearchConfig
    metrics: Dict[str, float]
    gpu: Dict[str, float]
    walltime_s: float

    def ranking_key(self) -> Tuple[float, float, float]:
        return (
            self.metrics.get("qd_score", 0.0),
            self.gpu.get("avg_util", 0.0),
            self.metrics.get("max_fitness", 0.0),
        )


def get_default_grid() -> List[SearchConfig]:
    """Return a curated hyperparameter grid."""

    shared = {
        "num_init_cvt_samples": 30000,
        "episode_length": 100,
        "num_iterations": 200,
        "log_period": 10,
        "variation_percentage": 0.9,
        "seed": 42,
    }
    candidates = [
        {"batch_size": 1024, "num_centroids": 512, "variation_percentage": 0.8},
        {"batch_size": 2048, "num_centroids": 768, "variation_percentage": 0.9},
        {"batch_size": 3072, "num_centroids": 1024, "variation_percentage": 0.95},
        {"batch_size": 4096, "num_centroids": 1024, "variation_percentage": 0.85},
        {"batch_size": 2048, "num_centroids": 640, "variation_percentage": 0.75},
    ]
    return [SearchConfig(**shared, **candidate) for candidate in candidates]


class PlayStepFn:
    """Wrapper describing how a genome interacts with the Brax environment."""

    def __init__(self, env, policy_network: DefaultGenome, state: State):
        self.env = env
        self.policy_network = policy_network
        self.state = state
        self._env_step = jax.jit(env.step)

    def __call__(self, env_state, policy_params, key):
        del key  # Unused PRNG key kept for API parity
        actions = self.policy_network.forward(self.state, policy_params, env_state.obs)
        state_desc = env_state.info["state_descriptor"]
        next_state = self._env_step(env_state, actions)
        transition = QDTransition(
            obs=env_state.obs,
            next_obs=next_state.obs,
            rewards=next_state.reward,
            dones=next_state.done,
            actions=actions,
            truncations=next_state.info["truncation"],
            state_desc=state_desc,
            next_state_desc=next_state.info["state_descriptor"],
        )
        return next_state, policy_params, key, transition


def _build_policy(env, state: State) -> DefaultGenome:
    return DefaultGenome(
        num_inputs=env.observation_size,
        num_outputs=env.action_size,
        node_gene=BiasNode(
            activation_options=ACT.tanh,
            aggregation_options=AGG.sum,
        ),
        output_transform=ACT.tanh,
        max_conns=500,
    )


def _make_variation_fn(policy_network: DefaultGenome, state: State):
    def variation_fn(parents1, parents2, key):
        nodes1, conns1 = parents1
        nodes2, conns2 = parents2
        num = nodes1.shape[0]
        keys = jax.random.split(key, num)
        child_nodes, child_conns = jax.vmap(
            lambda k, n1, c1, n2, c2: policy_network.execute_crossover(
                state, k, n1, c1, n2, c2
            ),
            in_axes=(0, 0, 0, 0, 0),
        )(keys, nodes1, conns1, nodes2, conns2)
        return child_nodes, child_conns

    return variation_fn


def _make_mutation_fn(policy_network: DefaultGenome, state: State):
    def mutation_fn(individuals, key):
        nodes, conns = individuals
        num = nodes.shape[0]
        keys = jax.random.split(key, num)
        max_node_key = jnp.max(
            jnp.where(jnp.isnan(nodes[:, :, 0]), -jnp.inf, nodes[:, :, 0])
        )
        conn_markers = jnp.max(
            jnp.where(jnp.isnan(conns[:, :, 2]), -jnp.inf, conns[:, :, 2])
        )
        max_node_key = jnp.where(jnp.isfinite(max_node_key), max_node_key, 0)
        conn_markers = jnp.where(jnp.isfinite(conn_markers), conn_markers, 0)
        new_node_keys = jnp.arange(num) + max_node_key + 1
        new_conn_markers = jnp.arange(num * 3).reshape(num, 3) + conn_markers + 1
        mutated_nodes, mutated_conns = jax.vmap(
            lambda k, ns, cs, node_key, conn_key: policy_network.execute_mutation(
                state, k, ns, cs, node_key, conn_key
            ),
            in_axes=(0, 0, 0, 0, 0),
        )(keys, nodes, conns, new_node_keys, new_conn_markers)
        return mutated_nodes, mutated_conns

    return mutation_fn


def run_single_config(env_name: str, config: SearchConfig, *, device_index: int = 0) -> RunResult:
    key = jax.random.PRNGKey(config.seed)
    env = environments.create(env_name, episode_length=config.episode_length)
    reset_fn = jax.jit(env.reset)
    state = State()
    policy_network = _build_policy(env, state)
    key, subkey = jax.random.split(key)
    init_keys = jax.random.split(subkey, config.batch_size)
    init_variables = jax.vmap(policy_network.initialize, in_axes=(None, 0))(state, init_keys)

    play_step_fn = PlayStepFn(env, policy_network, state)
    descriptor_extraction_fn = environments.descriptor_extractor[env_name]

    def scoring_function(policies_params, scoring_key):
        nodes, conns = policies_params
        transformed = jax.vmap(
            lambda ns, cs: policy_network.transform(state, ns, cs),
            in_axes=(0, 0),
        )(nodes, conns)
        return scoring_function_brax_envs(
            transformed,
            scoring_key,
            config.episode_length,
            reset_fn,
            play_step_fn,
            descriptor_extraction_fn,
        )

    reward_offset = environments.reward_offset[env_name]
    metrics_function = functools.partial(
        default_qd_metrics,
        qd_offset=reward_offset * config.episode_length,
    )

    variation_fn = _make_variation_fn(policy_network, state)
    mutation_fn = _make_mutation_fn(policy_network, state)
    mixing_emitter = MixingEmitter(
        mutation_fn=mutation_fn,
        variation_fn=variation_fn,
        variation_percentage=config.variation_percentage,
        batch_size=config.batch_size,
    )

    map_elites = MAPElites(
        scoring_function=scoring_function,
        emitter=mixing_emitter,
        metrics_function=metrics_function,
    )

    key, subkey = jax.random.split(key)
    centroids = compute_cvt_centroids(
        num_descriptors=env.descriptor_length,
        num_init_cvt_samples=config.num_init_cvt_samples,
        num_centroids=config.num_centroids,
        minval=0.0,
        maxval=1.0,
        key=subkey,
    )

    key, subkey = jax.random.split(key)
    repertoire, emitter_state, init_metrics = map_elites.init(init_variables, centroids, subkey)
    init_metrics = jax.tree_util.tree_map(jnp.asarray, init_metrics)

    metrics = {
        "iteration": jnp.array([0], dtype=jnp.int32),
        "qd_score": jnp.array([init_metrics["qd_score"]]),
        "coverage": jnp.array([init_metrics["coverage"]]),
        "max_fitness": jnp.array([init_metrics["max_fitness"]]),
        "time": jnp.array([0.0], dtype=jnp.float32),
    }

    map_elites_scan_update = map_elites.scan_update
    total_start = time.time()
    gpu_monitor = GPUUsageMonitor(device_index=device_index)

    with gpu_monitor:
        loop = tqdm(range(config.num_loops), desc="training", leave=False)
        for i in loop:
            loop_start = time.time()
            (repertoire, emitter_state, key), batch_metrics = jax.lax.scan(
                map_elites_scan_update,
                (repertoire, emitter_state, key),
                (),
                length=config.log_period,
            )
            duration = time.time() - loop_start
            iterations = jnp.arange(
                1 + config.log_period * i,
                1 + config.log_period * (i + 1),
                dtype=jnp.int32,
            )
            batch_metrics["iteration"] = iterations
            batch_metrics["time"] = jnp.repeat(duration, config.log_period)
            metrics = {
                name: jnp.concatenate([metrics[name], batch_metrics[name]])
                for name in metrics
            }
            loop.set_postfix({
                "qd": float(metrics["qd_score"][-1]),
                "cov": float(metrics["coverage"][-1]),
                "gpu": f"{gpu_monitor.summary().get('avg_util', 0.0):.1f}%",
            })

    walltime_s = time.time() - total_start
    final_metrics: Dict[str, float] = {}
    for name, values in metrics.items():
        last = jax.device_get(values[-1])
        if name == "iteration":
            final_metrics[name] = int(last)
        else:
            final_metrics[name] = float(last)
    final_metrics["iterations"] = int(final_metrics["iteration"])
    gpu_stats = gpu_monitor.summary()

    return RunResult(
        config=config,
        metrics=final_metrics,
        gpu=gpu_stats,
        walltime_s=walltime_s,
    )


def select_best(results: Iterable[RunResult]) -> Optional[RunResult]:
    best: Optional[RunResult] = None
    for result in results:
        if best is None or result.ranking_key() > best.ranking_key():
            best = result
    return best


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Hyperparameter search for MAP-Elites with TensorNEAT genomes.",
    )
    parser.add_argument(
        "env",
        type=str,
        help="Brax environment name (e.g. walker2d_uni, ant_uni, humanoid_uni)",
    )
    parser.add_argument(
        "--device-index",
        type=int,
        default=0,
        help="GPU index to monitor with NVML.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("tensorneat_mapelites_search.json"),
        help="Path to store the aggregated results.",
    )
    parser.add_argument(
        "--grid",
        type=Path,
        help="Optional JSON file with custom hyperparameter grid.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Base RNG seed applied to all configurations.",
    )
    return parser.parse_args()


def load_grid(path: Path, base_seed: int) -> List[SearchConfig]:
    data = json.loads(path.read_text())
    configs = []
    for raw in data:
        raw.setdefault("seed", base_seed)
        configs.append(SearchConfig(**raw))
    return configs


def main() -> None:
    _ensure_gpu_platform()
    args = parse_args()
    grid = load_grid(args.grid, args.seed) if args.grid else get_default_grid()
    base_seed = args.seed if args.seed is not None else 42

    results: List[RunResult] = []
    bar = tqdm(range(len(grid)), desc="configs")
    for idx in bar:
        cfg = grid[idx]
        seed = cfg.seed if args.grid else base_seed + idx
        cfg_with_seed = SearchConfig(**{**asdict(cfg), "seed": seed})
        bar.set_postfix(
            {
                "batch": cfg_with_seed.batch_size,
                "centroids": cfg_with_seed.num_centroids,
            }
        )
        result = run_single_config(
            args.env,
            cfg_with_seed,
            device_index=args.device_index,
        )
        results.append(result)
        bar.set_postfix({
            "best_qd": f"{max(r.metrics['qd_score'] for r in results):.2f}",
            "last_gpu": f"{result.gpu.get('avg_util', 0.0):.1f}%",
        })

    best = select_best(results)

    payload = {
        "env": args.env,
        "results": [
            {
                "config": asdict(res.config),
                "metrics": res.metrics,
                "gpu": res.gpu,
                "walltime_s": res.walltime_s,
            }
            for res in results
        ],
        "best": {
            "config": asdict(best.config) if best else None,
            "metrics": best.metrics if best else None,
            "gpu": best.gpu if best else None,
            "walltime_s": best.walltime_s if best else None,
        },
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2))

    if best is None:
        print("No configuration succeeded.")
        return

    print("Best configuration:")
    print(json.dumps(payload["best"], indent=2))


if __name__ == "__main__":
    main()
