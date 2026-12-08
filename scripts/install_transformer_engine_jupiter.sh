#!/usr/bin/env bash
set -euo pipefail

project_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
python="${1:-$project_root/.venv/bin/python}"
uv="${UV_PATH:-uv}"

if [[ ! -x "$python" ]]; then
    echo "Pass the Python executable from an existing WeatherGenerator GPU environment." >&2
    exit 1
fi

module load Stages/2025 CUDA/12

"$python" -c '
import sys
import torch

if sys.version_info[:2] != (3, 12) or torch.__version__ != "2.9.1+cu126" or torch.version.cuda != "12.6":
    raise SystemExit("Expected Python 3.12 and PyTorch 2.9.1+cu126.")
'

site_packages="$("$python" -c 'import sysconfig; print(sysconfig.get_path("purelib"))')"
nvidia_includes="$(find -L "$site_packages/nvidia" -mindepth 2 -maxdepth 2 -type d -name include -printf '%p:' | sed 's/:$//')"
export CPATH="${nvidia_includes}${CPATH:+:$CPATH}"

build_tmp="$(mktemp -d "${SCRATCH:-$(dirname "$(dirname "$site_packages")")}/te-build.XXXXXX")"
trap 'rmdir "$build_tmp" 2>/dev/null || true' EXIT
export TMPDIR="$build_tmp"
export MAX_JOBS="${MAX_JOBS:-2}"

"$uv" pip install --python "$python" --no-build-isolation 'transformer_engine[pytorch]==2.12.0'
"$python" -c 'import transformer_engine; import transformer_engine.pytorch; print("Transformer Engine " + transformer_engine.__version__)'
