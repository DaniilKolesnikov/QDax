import pickle
import pathlib
from typing import Any, Dict, Optional

import numpy as np
from tqdm import tqdm
import time
import functools

import jax
import jax.numpy as jnp

from qdax.core.map_elites import MAPElites
from qdax.core.containers.mapelites_repertoire import compute_cvt_centroids, compute_euclidean_centroids, MapElitesRepertoire
import qdax.tasks.brax.v2 as environments
from qdax.tasks.brax.v2.env_creators import scoring_function_brax_envs 
from qdax.core.neuroevolution.buffers.buffer import QDTransition
from qdax.core.emitters.standard_emitters import MixingEmitter
from qdax.utils.plotting import plot_map_elites_results

from qdax.utils.metrics import CSVLogger, default_qd_metrics

from tensorneat.genome import DefaultGenome, BiasNode, DefaultNode, DefaultConn, DefaultMutation
from tensorneat.common import State, ACT, AGG


def _tree_to_numpy(tree):
    if tree is None:
        return None
    return jax.tree_util.tree_map(lambda x: jax.device_get(x), tree)


def _tree_to_device(tree):
    if tree is None:
        return None
    return jax.tree_util.tree_map(
        lambda x: jnp.asarray(x) if isinstance(x, np.ndarray) else x,
        tree,
    )


def save_map_elites_checkpoint(
    directory: str | pathlib.Path,
    repertoire: MapElitesRepertoire,
    hyperparams: dict,
    *,
    metrics: Optional[Dict[str, jnp.ndarray]] = None,
    extra_state: Optional[Any] = None,
    iteration: Optional[int] = None,
    filename: str = "map_elites_checkpoint.pkl",
) -> pathlib.Path:
    """Store the MAP-Elites state (TensorNEAT genomes included) for later reuse."""

    directory = pathlib.Path(directory)
    directory.mkdir(parents=True, exist_ok=True)

    payload: Dict[str, Any] = {
        "repertoire": _tree_to_numpy(repertoire),
        "metrics": _tree_to_numpy(metrics),
        "extra_state": _tree_to_numpy(extra_state),
        "iteration": None if iteration is None else int(iteration),
        "hyperparams": hyperparams,
    }

    checkpoint_path = directory / filename
    with checkpoint_path.open("wb") as fp:
        pickle.dump(payload, fp)

    print(f"MAP-Elites checkpoint saved to {checkpoint_path}")
    return checkpoint_path


def load_map_elites_checkpoint(
    directory: str | pathlib.Path,
    *,
    filename: str = "map_elites_checkpoint.pkl",
) -> Dict[str, Any]:
    """Load a previously saved MAP-Elites state so optimisation can resume."""

    directory = pathlib.Path(directory)
    checkpoint_path = directory / filename
    with checkpoint_path.open("rb") as fp:
        payload: Dict[str, Any] = pickle.load(fp)

    repertoire = _tree_to_device(payload.get("repertoire"))
    emitter_state = _tree_to_device(payload.get("emitter_state"))
    rng_key = jnp.asarray(payload.get("rng_key"))
    metrics = _tree_to_device(payload.get("metrics"))
    extra_state = _tree_to_device(payload.get("extra_state"))

    restored = {
        "repertoire": repertoire,
        "metrics": metrics,
        "extra_state": extra_state,
        "iteration": payload.get("iteration"),
        "hyperparams": payload.get("hyperparams"),
    }
    print(f"Loaded MAP-Elites checkpoint from {checkpoint_path}")
    return restored


def run(hyperparams: dict):
    """
    Run a Map-Elites experiment with the given hyperparameters.
    """

    print("initializing...")

    # Init environment
    env = environments.create(hyperparams['env_name'], episode_length=hyperparams['episode_length'])
    reset_fn = jax.jit(env.reset)

    # Init a random key
    key = jax.random.key(hyperparams['seed'])


    state = State()
    # Init policy network

    policy_network = DefaultGenome(
                    num_inputs=env.observation_size,
                    num_outputs=env.action_size,
                    # init_hidden_layers=(30,),
                    mutation=DefaultMutation(
                        conn_add=hyperparams['conn_add'],
                        conn_delete=hyperparams['conn_delete'],
                        node_add=hyperparams['node_add'],
                        node_delete=hyperparams['node_delete'],
                    ),
                    node_gene=hyperparams['node_gene'](
                        activation_options=hyperparams['activation_options'],
                    ),
                    conn_gene=hyperparams['conn_gene'](
                    ),
                    output_transform=ACT.tanh,
                    max_conns=(env.observation_size * env.action_size) * 3,
                    max_nodes=(env.observation_size + env.action_size) * 3 
                )

    # Init population of controllers
    key, subkey = jax.random.split(key)
    keys = jax.random.split(subkey, num=hyperparams['batch_size'])
    # fake_batch = jnp.zeros(shape=(batch_size, env.observation_size))
    init_variables = jax.vmap(policy_network.initialize, in_axes=(None, 0))(state, keys)

    print("initial batch of individuals created.")

    class PlayStepFn:
        """
        Play an environment step and return the updated state and the transition.
        """
        def __init__(self, policy_network: DefaultGenome, state =State()):
            self.policy_network = policy_network
            self.state = state

        def __call__(self, env_state, policy_params, key):
            actions = self.policy_network.forward(self.state, policy_params, env_state.obs)
            # actions = policy_network.apply(policy_params, env_state.obs)

            state_desc = env_state.info["state_descriptor"]
            next_state = env.step(env_state, actions)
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
        
    play_step_fn = PlayStepFn(policy_network, state)

    descriptor_extraction_fn = environments.descriptor_extractor[hyperparams['env_name']]

    def scoring_function(policies_params, key):
        nodes, conns = policies_params
        transformed = jax.vmap(policy_network.transform, in_axes=(None, 0, 0))(state, nodes, conns)

        return scoring_function_brax_envs(transformed, key, hyperparams['episode_length'], reset_fn, play_step_fn, descriptor_extraction_fn)
    
    # Get minimum reward value to make sure qd_score are positive
    reward_offset = environments.reward_offset[hyperparams['env_name']]

    # Define a metrics function
    metrics_function = functools.partial(
        default_qd_metrics,
        qd_offset=reward_offset * hyperparams['episode_length'],
    )

    class VariationFn:
        def __init__(self, policy_network: DefaultGenome, state=State()):
            self.policy_network = policy_network
            self.state = state

        def __call__(self, parents1, parents2, key):
            nodes1, conns1 = parents1
            nodes2, conns2 = parents2
            child_nodes, child_conns = jax.vmap(self.policy_network.execute_crossover, in_axes=(None, None, 0, 0, 0, 0))(self.state, key, nodes1, conns1, nodes2, conns2)
            return (child_nodes, child_conns)
        
    class MutationFn:
        def __init__(self, policy_network: DefaultGenome, max_node_key, max_conn_key, state=State()):
            self.policy_network = policy_network
            self.state = state
            self.max_node_key = max_node_key
            self.max_conn_key = max_conn_key

        def __call__(self, individuals, key):
            nodes, conns = individuals
            num = nodes.shape[0]
            new_node_keys = jnp.arange(num) + self.max_node_key + 1
            new_conn_markers = (
                    jnp.arange(num * 3).reshape(num, 3) + 
                    self.max_conn_key + 1
                )
            self.max_node_key += num
            self.max_conn_key += num * 3
            
            mutated_nodes, mutated_conns = jax.vmap(self.policy_network.execute_mutation, in_axes=(None, None, 0, 0, 0, 0))(self.state, key, nodes, conns, new_node_keys, new_conn_markers)
            return (mutated_nodes, mutated_conns)
        
    # Define emitter
    variation_fn = VariationFn(policy_network, state)

    nodes, conns = init_variables

    max_node_key = jnp.max(jnp.where(~jnp.isnan(nodes[:, :, 0]), nodes[:, :, 0], 0))
    max_conn_markers = jnp.max(
                    jax.vmap(lambda s, c: c[2], in_axes=(None, 0))(
                        state, conns
                    ), initial=0
                )
    mutation_fn = MutationFn(policy_network, max_node_key, max_conn_markers, state)

    mixing_emitter = MixingEmitter(
        mutation_fn=mutation_fn,
        variation_fn=variation_fn,
        variation_percentage=hyperparams['variation_percentage'],
        batch_size=hyperparams['batch_size']
    )

    # Instantiate MAP-Elites
    map_elites = MAPElites(
        scoring_function=scoring_function,
        emitter=mixing_emitter,
        metrics_function=metrics_function,
    )

    # Compute the centroids
    # key, subkey = jax.random.split(key)
    # centroids = compute_cvt_centroids(
    #     num_descriptors=env.descriptor_length,
    #     num_init_cvt_samples=50000,
    #     num_centroids=num_centroids,
    #     minval=min_descriptor,
    #     maxval=max_descriptor,
    #     key=subkey,
    # )

    centroids = compute_euclidean_centroids(
        grid_shape=hyperparams['grid_shape'],
        minval=hyperparams['minval'],
        maxval=hyperparams['maxval'],
    )

    # Compute initial repertoire and emitter state
    key, subkey = jax.random.split(key)
    repertoire, emitter_state, init_metrics = map_elites.init(init_variables, centroids, subkey)

    print("initial repertoire and emitter state created.")

    log_period = 10
    num_loops = hyperparams['num_iterations'] // log_period

    # Initialize metrics
    metrics = {key: jnp.array([]) for key in ["iteration", "qd_score", "coverage", "max_fitness", "time", "ask_time", "score_time", "tell_time"]}

    # Set up init metrics
    init_metrics = jax.tree.map(lambda x: jnp.array([x]) if x.shape == () else x, init_metrics)
    init_metrics["iteration"] = jnp.array([0], dtype=jnp.int32)
    init_metrics["time"] = jnp.array([0.0])  # No time recorded for initialization

    # Convert init_metrics to match the metrics dictionary structure
    metrics = jax.tree.map(lambda metric, init_metric: jnp.concatenate([metric, init_metric], axis=0), metrics, init_metrics)

    # Initialize CSV logger
    csv_logger = CSVLogger(
        "mapelites-logs.csv",
        header=list(metrics.keys())
    )

    # Log initial metrics
    csv_logger.log(jax.tree.map(lambda x: x[-1], metrics))



    # Main loop
    map_elites_scan_update = map_elites.scan_update
    for i in tqdm(range(num_loops)):
        start_time = time.time()
        (
            repertoire,
            emitter_state,
            key,
        ), current_metrics = jax.lax.scan(
            map_elites_scan_update,
            (repertoire, emitter_state, key),
            (),
            length=log_period,
        )
        timelapse = time.time() - start_time

        # Metrics
        current_metrics["iteration"] = jnp.arange(1+log_period*i, 1+log_period*(i+1), dtype=jnp.int32)
        current_metrics["time"] = jnp.repeat(timelapse, log_period)
        metrics = jax.tree.map(lambda metric, current_metric: jnp.concatenate([metric, current_metric], axis=0), metrics, current_metrics)

        # Log
        csv_logger.log(jax.tree.map(lambda x: x[-1], metrics))

    return repertoire, metrics