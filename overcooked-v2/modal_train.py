"""Run overcooked-v2 training, evaluation, and timing checks on Modal.

Before the first run, make sure the JaxMARL submodule is checked out locally:

    git submodule update --init -- overcooked-v2/JaxMARL

Usage (from the repository root):

    # Benchmark one warm-up and three measured Coordination Ring PPO updates
    modal run overcooked-v2/modal_train.py::benchmark_main --gpu A10 --epochs 4 --optimized

    # Train; --detach keeps the run alive if you close your terminal
    modal run --detach overcooked-v2/modal_train.py::train_main --config overcooked-v2/configs/coord_ring.yaml --seed 42

    # Check settings only
    modal run overcooked-v2/modal_train.py::train_main --dry-run

    # Resume an interrupted run (folder name as listed in the volume)
    modal run --detach overcooked-v2/modal_train.py::train_main --resume coord_ring-seed42-<timestamp>

    # Evaluate a finished (or checkpointed) run; writes replay.html and rollout.gif
    modal run overcooked-v2/modal_train.py::eval_main --run coord_ring-seed42-<timestamp>

    # Browse / download results
    modal volume ls overcooked-outputs train/
    modal volume get overcooked-outputs train/<run-folder> ./local-results/
    modal volume get overcooked-outputs evaluate/<eval-folder> ./local-results/
"""
import json
import subprocess
import sys
import threading
from pathlib import Path
from tempfile import TemporaryDirectory, mkdtemp

import modal

PROJECT = Path(__file__).resolve().parent
REMOTE_PROJECT = "/app/overcooked-v2"
REMOTE_OUTPUTS = f"{REMOTE_PROJECT}/outputs"
SHARED = PROJECT.parent / "evals-sharing-website" / "shared"

#GPU = "L4"  # any of "T4", "L4", "A10G", "A100" works; 8 GB (RTX 3070) was enough locally
GPU = "T4"
COMMIT_EVERY_SECONDS = 60

app = modal.App("overcooked-v2")
benchmark_app = modal.App("overcooked-v2-benchmark")
vol = modal.Volume.from_name("overcooked-outputs", create_if_missing=True)

image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("git")
    # Strip the editable "-e ./JaxMARL[algs]" line (and comments) at build time.
    .add_local_file(str(PROJECT / "requirements-gpu.lock.txt"), "/tmp/lock.txt", copy=True)
    .run_commands(
        "grep -vE '^(-|#)' /tmp/lock.txt > /tmp/pins.txt",
        "pip install -r /tmp/pins.txt",
    )
    .env({
        "PYTHONPATH": REMOTE_PROJECT,
        "JAX_PLATFORMS": "cuda,cpu",
    })
    .add_local_dir(
        str(PROJECT),
        REMOTE_PROJECT,
        copy=True,
        ignore=["outputs/", ".cache/", ".venv*/", "**/__pycache__/", "**/.git"],
    )
    .add_local_dir(str(SHARED), "/app/evals-sharing-website/shared", copy=True,
                   ignore=["**/__pycache__/"])
    .run_commands(f"pip install --no-deps -e {REMOTE_PROJECT}/JaxMARL")
)


@benchmark_app.function(image=image, gpu="A10", timeout=20 * 60)
def benchmark(epochs: int, optimized: bool) -> dict[str, str]:
    options = {"host_logging": True}
    command_buffer = ""
    if optimized:
        options["gru_unroll"] = 16
        command_buffer = "FUSION,CUBLAS,CUSTOM_CALL,CUDNN"

    with TemporaryDirectory(prefix="coord-ring-ppo-") as work:
        output = Path(work) / "benchmark"
        subprocess.run(
            [sys.executable, "-u", "benchmarks/ppo.py", "--output", str(output),
             "--seed", "42", "--num-envs", "256", "--num-steps", "256",
             "--minibatches", "64", "--epochs", str(epochs), "--warmup", "1",
             "--samples", "3", "--chunk", "1", "--command-buffer", command_buffer,
             "--options", json.dumps(options)],
            cwd=REMOTE_PROJECT,
            check=True,
        )
        return {name: (output / name).read_text() for name in (
            "result.json", "metadata.json", "config.json",
        )}


@benchmark_app.local_entrypoint()
def benchmark_main(gpu: str = "A10", epochs: int = 4, optimized: bool = False):
    if epochs not in (1, 4):
        raise ValueError("Use 1 epoch for the Mac comparison or 4 for the RTX 3070 comparison.")

    files = benchmark.with_options(gpu=gpu).remote(epochs, optimized)
    parent = PROJECT / "outputs" / "performance"
    parent.mkdir(parents=True, exist_ok=True)
    output = Path(mkdtemp(prefix="modal-coord-ring-", dir=parent))
    for name, contents in files.items():
        (output / name).write_text(contents)
    result = json.loads(files["result.json"])
    print(f"{result['warmed_median_seconds_per_update']:.2f} s/update, "
          f"{result['environment_steps_per_second']:,.0f} env steps/s")
    print(f"Benchmark results saved in {output}")


def _run_with_commits(cmd: list[str]) -> None:
    """Run a command, streaming output, and commit the volume periodically.

    Periodic commits mean checkpoints survive a crash or timeout, so the run can
    be restarted with --resume.
    """
    stop = threading.Event()

    def committer():
        while not stop.wait(COMMIT_EVERY_SECONDS):
            try:
                vol.commit()
            except Exception as exc:  # keep training even if a commit fails
                print(f"[modal] volume commit failed: {exc}", flush=True)

    thread = threading.Thread(target=committer, daemon=True)
    thread.start()
    try:
        subprocess.run(cmd, cwd=REMOTE_PROJECT, check=True)
    finally:
        stop.set()
        thread.join()
        vol.commit()


@app.function(
    image=image,
    gpu=GPU,
    volumes={REMOTE_OUTPUTS: vol},
    timeout= 2 * 60 * 60,  # raise if the full 10M-step run needs longer (24h max)
)
def train(config_yaml: str | None = None, seed: int | None = None,
          resume: str | None = None, dry_run: bool = False) -> None:
    cmd = ["python", "train.py"]
    if resume:
        # The run's own config.json and RNG state are used; --seed is not allowed.
        cmd += ["--resume", f"{REMOTE_OUTPUTS}/train/{resume}"]
    else:
        if config_yaml is not None:
            Path("/tmp/config.yaml").write_text(config_yaml)
            cmd += ["--config", "/tmp/config.yaml"]
        if seed is not None:
            cmd += ["--seed", str(seed)]
    if dry_run:
        cmd.append("--dry-run")
    print("Running:", " ".join(cmd), flush=True)
    _run_with_commits(cmd)


@app.function(
    image=image,
    gpu=GPU,
    volumes={REMOTE_OUTPUTS: vol},
    timeout=60 * 60,
)
def evaluate(run: str | None = None, untrained: bool = False,
             episodes: int | None = None, eval_seed: int | None = None) -> None:
    # Pick up checkpoints/results committed by the training container.
    vol.reload()
    cmd = ["python", "evaluate.py"]
    if untrained:
        cmd.append("--untrained")
    else:
        if not run:
            raise ValueError("Pass --run <run-folder> or --untrained.")
        cmd += ["--run", f"outputs/train/{run}"]  # relative to overcooked-v2, like run.sh
    if episodes is not None:
        cmd += ["--episodes", str(episodes)]
    if eval_seed is not None:
        cmd += ["--eval-seed", str(eval_seed)]
    print("Running:", " ".join(cmd), flush=True)
    _run_with_commits(cmd)


@app.local_entrypoint()
def train_main(config: str = "", seed: int = -1, resume: str = "", dry_run: bool = False):
    config_yaml = Path(config).read_text() if config else None
    train.remote(
        config_yaml=config_yaml,
        seed=None if seed < 0 else seed,
        resume=resume or None,
        dry_run=dry_run,
    )


@app.local_entrypoint()
def eval_main(run: str = "", untrained: bool = False, episodes: int = -1, eval_seed: int = -1):
    evaluate.remote(
        run=run or None,
        untrained=untrained,
        episodes=None if episodes < 0 else episodes,
        eval_seed=None if eval_seed < 0 else eval_seed,
    )
