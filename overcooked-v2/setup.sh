#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "$0")"

# Optional machine settings; command-line platform choices take precedence.
if [[ -f ../.local/overcooked.env ]]; then
    source ../.local/overcooked.env
fi
venv_path="${OVC_VENV:-$PWD/.venv}"
venv_python=python3
if [[ $# -gt 1 ]]; then
    echo 'Usage: bash setup.sh [--cpu|--gpu|--graft]' >&2
    exit 2
fi
case "${1:-}" in
    "") requirements="${OVC_REQUIREMENTS:-requirements.txt}" ;;
    --cpu) requirements=requirements.txt ;;
    --gpu) requirements=requirements-gpu.lock.txt ;;
    --graft)
        if [[ "$(uname -sm)" != "Darwin arm64" ]] || (( $(sw_vers -productVersion | cut -d. -f1) < 26 )); then
            echo 'jax-graft needs Apple Silicon and macOS 26 or later.' >&2
            exit 1
        fi
        requirements=requirements-graft.txt
        venv_python=python3.12
        ;;
    --help|-h) echo 'Usage: bash setup.sh [--cpu|--gpu|--graft]'; exit 0 ;;
    *) echo 'Usage: bash setup.sh [--cpu|--gpu|--graft]' >&2; exit 2 ;;
esac

# Fetch only our pinned JaxMARL dependency; its optional nested environments
# are not needed for OvercookedV2.
project_root="$(cd .. && pwd)"
git -C "$project_root" submodule update --init -- overcooked-v2/JaxMARL

revision="$(tr -d '\r\n' < UPSTREAM_REVISION)"
if [[ "$(git -C JaxMARL rev-parse HEAD)" != "$revision" ]]; then
    echo 'JaxMARL revision differs from UPSTREAM_REVISION; inspect local changes before switching.' >&2
    exit 1
fi

# Keep packages isolated; a machine profile can choose another location.
if [[ ! -f "$venv_path/pyvenv.cfg" ]]; then
    "$venv_python" -m venv "$venv_path"
fi
if ! "$venv_path/bin/python" -m pip --version >/dev/null 2>&1; then
    "$venv_path/bin/python" -m ensurepip --upgrade
fi

"$venv_path/bin/python" -m pip install -r "$requirements"
"$venv_path/bin/python" -m pip check

if [[ "${1:-}" == --graft ]]; then
    JAX_PLATFORMS=mtl,cpu "$venv_path/bin/python" - <<'PYTHON'
import jax
import jax.numpy as jnp

result = jax.jit(lambda x: x + 1)(jnp.arange(4)).block_until_ready()
if result.device.platform != "mtl" or result.tolist() != [1, 2, 3, 4]:
    raise RuntimeError(f"Graft device check failed on {result.device}")
print(f"Graft JIT check passed on {result.device}")
PYTHON
fi
