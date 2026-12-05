"""Run the variable-room experiment from overcooked-v2/."""

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
from statistics import median
from time import perf_counter

import jax
import numpy as np
from omegaconf import OmegaConf
import wandb

import checkpoint as ckpt
from jaxmarl.environments.overcooked_v2.settings import DELIVERY_REWARD
from rRewrite.baseIPPO import training
from rRewrite.environments.variable_rooms import RoomBatch
from train import runtime_info, save_results


def settings():
    config = OmegaConf.to_container(OmegaConf.load("configs/baseline.yaml"), resolve=True)
    config.update(TOTAL_TIMESTEPS=30_000_000, REW_SHAPING_HORIZON=15_000_000,
                  GRU_UNROLL=16, ROOM_GENERATOR=dict(min_size=5, max_size=9,
                                                     shape_count=2048, shape_seed=42))
    config["ENV_KWARGS"]["layout"] = "variable_room"
    config["RUNTIME"]["XLA_FLAGS"] = runtime_info()["xla_flags"].split()
    return config


def run(config, *, train=False, max_seconds_per_update=6.85):
    """Time normal PPO updates and optionally continue the same run if fast enough."""
    env_kwargs = dict(config["ENV_KWARGS"])
    env_kwargs.pop("layout")
    batch = RoomBatch(**env_kwargs, **config["ROOM_GENERATOR"])
    init, update = training.make_trainer(config, custom_env=batch)
    advance = jax.jit(update, static_argnums=1)
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    parent = "train" if train else "benchmarks"
    output = Path("outputs") / parent / f"variable-rooms-seed{config['SEED']}-{timestamp}"
    output.mkdir(parents=True)
    (output / "config.json").write_text(json.dumps(config, indent=2))
    metadata = dict(upstream_revision=Path("UPSTREAM_REVISION").read_text().strip(),
                    **runtime_info())
    (output / "metadata.json").write_text(json.dumps(metadata, indent=2))
    print(f"Output: {output.resolve()}", flush=True)

    start = perf_counter()
    state = jax.jit(init)(jax.random.PRNGKey(config["SEED"]))
    interval = config["CHECKPOINT_INTERVAL_UPDATES"]
    metrics, timings = {}, []
    total = config["NUM_UPDATES"]
    source = Path(training.__file__)
    with wandb.init(mode="disabled"):
        for done in range(0, total, 2):
            count = min(2, total - done)
            tick = perf_counter()
            state, result = advance(state, count)
            # The pinned WSL/CUDA runtime can hang on a combined readiness wait.
            # Use the same per-array synchronization as the fixture notebook.
            for leaf in jax.tree.leaves((state, result)):
                leaf.block_until_ready()
            jax.effects_barrier()
            seconds = (perf_counter() - tick) / count
            metrics = ckpt.concat_metrics([metrics, jax.device_get(result)])
            last = state[1]
            returns, lengths = jax.device_get((last.returned_episode_returns[:, 0],
                                               last.returned_episode_lengths[:, 0]))
            dishes = np.mean(returns[lengths > 0]) / DELIVERY_REWARD if (lengths > 0).any() else None
            completed = done + count
            print(f"{completed}/{total} | {seconds:.2f} s/update | "
                  f"last completed episodes, mean dishes: {dishes}", flush=True)
            if done > 0 and completed <= 8:
                timings.append(seconds)
            if completed == 8:
                speed = median(timings)
                report = dict(warm_seconds_per_update=timings, median_seconds_per_update=speed,
                              max_seconds_per_update=max_seconds_per_update,
                              projected_minutes=speed * total / 60, passed=speed <= max_seconds_per_update)
                (output / "timing.json").write_text(json.dumps(report, indent=2))
                print(f"Speed check: {report}", flush=True)
                if not train or not report["passed"]:
                    return output
            if train and (completed % interval == 0 or completed == total):
                ckpt.save_checkpoint(output, state, [metrics], completed, config, source,
                                     keep_last=config["CHECKPOINT_KEEP_LAST"])
    save_results(state, metrics, output, perf_counter() - start, None)
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", action="store_true", help="continue after the speed check")
    args = parser.parse_args()
    run(settings(), train=args.train)
