#!/bin/bash

# TODO: this is the root weathergenerator directory, rename the variable.
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && cd .. && pwd)"
PRIVATE_REPO_PATH="${WEATHERGEN_PRIVATE_REPO_PATH:-$SCRIPT_DIR/../WeatherGenerator-private}"

# The uv link mode this HPC expects (uv_link_mode in WeatherGenerator-private's
# hpc/<hpc>/config/paths.yml), if any.
hpc_uv_link_mode() {
  local platform_env="$PRIVATE_REPO_PATH/hpc/platform-env.py"
  [[ -x "$platform_env" ]] || return 0
  local errors
  errors=$(mktemp)
  if ! "$platform_env" uv-link-mode 2> "$errors"; then
    echo "Could not check the HPC's uv link mode ($(tail -n 1 "$errors"))." >&2
  fi
  rm -f "$errors"
}

# Stops if this HPC expects a link mode and UV_LINK_MODE is unset.
require_uv_link_mode() {
  local expected="$1"
  [[ -n "$expected" && -z "${UV_LINK_MODE:-}" ]] || return 0
  cat >&2 <<EOF

########################################################################
#  ERROR: UV_LINK_MODE is not set. This HPC expects
#  UV_LINK_MODE=$expected.
#
#  Add this line to your ~/.bashrc, open a new shell and run
#  ./scripts/actions.sh sync again:
#
#      export UV_LINK_MODE=$expected
#
#  Or keep a symlinked venv, at your own risk: it will likely break
#  when the shared uv cache is cleaned up.
#
#      export UV_LINK_MODE=symlink
########################################################################

EOF
  exit 1
}

# Warns loudly if the venv is symlinked on an HPC that expects another mode.
warn_symlinked_venv() {
  local expected="$1"
  [[ -n "$expected" && "$expected" != symlink ]] || return 0
  [[ "${UV_LINK_MODE:-}" == symlink ]] || return 0
  cat >&2 <<EOF

########################################################################
#  WARNING: UV_LINK_MODE=symlink, this HPC expects $expected.
#
#  Your venv is symlinked into the shared uv cache and will likely
#  break when the cache is cleaned up. Continuing at your own risk.
########################################################################

EOF
}

# Venv packages installed as symlinks.
symlinked_packages() {
  local metadata dist_info
  for metadata in .venv/lib/python3*/site-packages/*.dist-info/METADATA; do
    [[ -L "$metadata" ]] || continue
    dist_info=$(basename "$(dirname "$metadata")")
    echo "${dist_info%%-*}"
  done
}

case "$1" in
  sync)
    (
      cd "$SCRIPT_DIR" || exit 1
      expected_link_mode=$(hpc_uv_link_mode)
      require_uv_link_mode "$expected_link_mode"
      # Link mode: UV_LINK_MODE, otherwise pyproject.toml's.
      link_mode="${UV_LINK_MODE:-}"
      # Reinstall symlinked packages in the chosen link mode.
      relink=()
      if [[ -n "$link_mode" && "$link_mode" != symlink ]]; then
        packages=()
        while read -r package; do
          packages+=("$package")
        done < <(symlinked_packages)
        if (( ${#packages[@]} )); then
          echo "Relinking ${#packages[@]} symlinked packages as $link_mode"
          if (( ${#packages[@]} > 50 )); then
            echo "On a shared filesystem this can take half an hour. Faster: interrupt" \
              "(Ctrl-C), move the venv aside (mv .venv .venv.old) and sync again."
          fi
          for package in "${packages[@]}"; do
            relink+=(--reinstall-package "$package")
          done
        fi
      fi
      # Creates a virtual environment without checking the integrity of the cache.
      # If we are running on a mac, use the cpu extra
      if [[ "$(uname)" == "Darwin" ]]; then
        uv sync --all-packages --extra cpu "${relink[@]}"
        exit 0
      fi
      # Otherwise, use the gpu extra
      uv sync --all-packages --extra gpu "${relink[@]}"
      status=$?
      warn_symlinked_venv "$expected_link_mode"
      exit $status
    )
    ;;
  sync-safe)
    (
      # Creates a virtual environment, checking the integrity of the cache
      # and copying the files.
      # This is slower (+ 60 seconds to the sync) but it is prevents issues with
      # corrupted cache. These issues happen when a shared filesystem such as LUSTRE
      # is used along with symlinks and a SCRATCH deletion policy: some files from
      # cached packages may get deleted because they seem to not be touched enough.
      cd "$SCRIPT_DIR" || exit 1
      # --refresh --reinstall : LUSTRE may clean up some pieces of the cache.
      # This ensures basic integrity but it is too slow (adds 60 seconds to the sync) to do it on every sync. So we only do it on mac, where the cache is more likely to get corrupted.
      # --link-mode=copy overrides the pyproject.toml setting (symlink) to fully
      # detach installed files from the cache, so SCRATCH cleanups can't corrupt the venv.
      # If we are running on a mac, use the cpu extra
      if [[ "$(uname)" == "Darwin" ]]; then
        uv sync --all-packages --extra cpu --refresh --reinstall --link-mode=copy
        exit 0
      fi
      # Otherwise, use the gpu extra
      uv sync --all-packages --extra gpu --refresh --reinstall --link-mode=copy
    )
    ;;
  lint)
    (
      cd "$SCRIPT_DIR" || exit 1
      uv run --no-project --with "ruff==0.12.2" \
        ruff format --target-version py312 src/ scripts/ packages/ \
      && \
      uv run --no-project --with "ruff==0.12.2" \
        ruff check --target-version py312 --fix  src/ scripts/ packages/
    )
    ;;
  lint-check)
    (
      # Warning: make sure that the ruff versions are aligned
      # with pyproject.toml
      cd "$SCRIPT_DIR" || exit 1
      uv run --no-project --with "ruff==0.12.2" \
      ruff format --target-version py312 --check src/ scripts/ packages/ \
      && \
      uv run --no-project --with "ruff==0.12.2" \
        ruff check  --target-version py312 src/ scripts/ packages/ \
      && \
      uv run --no-project --with "pylint==4.0.3" \
        pylint src/ packages/
    )
    ;;
  type-check)
    (
      # The dependencies are rebuilt for each package to ensure that they do not rely on implicit imports.
      cd "$SCRIPT_DIR" || exit 1

      # weathergen-common
      uv sync --project packages/common --no-install-workspace
      uv run --project packages/common --frozen pyrefly check packages/common
      # Fail for errors on weathergen-common:
      if [ $? -ne 0 ]; then
        echo "Type checking failed for weathergen-common."
        exit 1
      fi

      # weathergen-metrics
      uv sync --project packages/metrics --no-install-workspace
      uv run --project packages/metrics --frozen pyrefly check packages/metrics
      # Fail for errors on weathergen-metrics:
      if [ $? -ne 0 ]; then
        echo "Type checking failed for weathergen-metrics."
        exit 1
      fi

      # weathergen-evaluate
      uv sync --project packages/evaluate --no-install-workspace --package weathergen-evaluate
      uv run --project packages/evaluate --frozen pyrefly check packages/evaluate

      # weathergen (root)
      # Install the whole workspace. It also needs the extra cpu option for the right version of pytorch.
      uv sync --all-packages --extra cpu --no-install-workspace
      uv run --all-packages pyrefly check src
      echo "Type checking completed."
    )
    ;;
  unit-test)
    (
      cd "$SCRIPT_DIR" || exit 1
      uv run --extra cpu pytest src/
    )
    ;;
  toml-check)
    (
      cd "$SCRIPT_DIR" || exit 1
      uv run --no-project python scripts/check_tomls.py
    )
    ;;
  wg-install)
    (
      echo "Test uv installation"
      export TEST_DIR="$(mktemp -d)"
      cd $TEST_DIR
      echo $TEST_DIR
      uv venv "$TEST_DIR/.venv"
      uv pip install "$SCRIPT_DIR" --python $TEST_DIR/.venv/bin/python || { rm -rf $TEST_DIR; exit 1; }
      echo "uv pip install successful"
      echo "Removing temp dir: $TEST_DIR"
      rm -rf $TEST_DIR
    )
    ;;
  integration-test-single)
    (
      cd "$SCRIPT_DIR" || exit 1
      uv sync --offline --all-packages --extra gpu
      uv run --offline pytest ./integration_tests/small1_test.py --verbose -s
    )
    ;;
  integration-test-jepa)
    (
      cd "$SCRIPT_DIR" || exit 1
      uv sync --offline --all-packages --extra gpu
      uv run --offline pytest ./integration_tests/jepa1_test.py --verbose -s
    )
    ;;
    integration-test)
    (
      cd "$SCRIPT_DIR" || exit 1
      uv sync --offline --all-packages --extra gpu
      uv run --offline pytest ./integration_tests/small_multi_stream_test.py --verbose -s
    );;
    integration-test-export)
    (
      cd "$SCRIPT_DIR" || exit 1
      uv sync --offline --all-packages --extra gpu
      uv run --offline pytest ./integration_tests/export_test.py --verbose -s
    );;
    integration-test-all)
    (
      cd "$SCRIPT_DIR" || exit 1
      uv sync --offline --all-packages --extra gpu
      uv run --offline pytest ./integration_tests/small1_test.py --verbose -s
      uv run --offline pytest ./integration_tests/small_multi_stream_test.py --verbose -s
      uv run --offline pytest ./integration_tests/jepa1_test.py --verbose -s
      uv run --offline pytest ./integration_tests/export_test.py --verbose -s
    );;
  create-links)
    (
      cd "$SCRIPT_DIR" || exit 1
      # Use an isolated yq cache to avoid corruption on shared filesystems.
      # See https://github.com/ecmwf/WeatherGenerator/issues/2298
      if [ -n "${WEATHERGEN_PRIVATE_CONF:-}" ]; then
        private_conf="$WEATHERGEN_PRIVATE_CONF"
      elif ! private_conf=$("$PRIVATE_REPO_PATH"/hpc/platform-env.py hpc-config); then
        echo "Failed to locate the private config." >&2
        exit 1
      fi
      echo "Private config: $private_conf"
      if ! working_dir=$(UV_CACHE_DIR="$(mktemp -d)" VIRTUAL_ENV="" \
        uvx yq -r .path_shared_working_dir "$private_conf"); then
        echo "Failed to read the shared working directory from $private_conf." >&2
        exit 1
      fi
      if [ ! -d "$working_dir" ]; then
        echo "Working directory $working_dir does not exist. Please check the configuration." >&2
        exit 1
      fi
      echo "Working directory: $working_dir"
      uv run --no-project python scripts/check_symlinks.py "$working_dir" "${@:2}"
    )
    ;;
  create-jupyter-kernel)
    (
      cd "$SCRIPT_DIR" || exit 1
      uv sync --all-packages
      uv run ipython kernel install --user --env VIRTUAL_ENV $(pwd)/.venv --name=weathergen_kernel --display-name "Python (WeatherGenerator)"
      echo "Jupyter kernel created. You can now use it in Jupyter Notebook or JupyterLab."
      echo "To use this kernel, select 'Python (WeatherGenerator)' from the kernel options in Jupyter Notebook or JupyterLab."
      echo "If you want to remove the kernel later, you can run:"
      echo "jupyter kernelspec uninstall weathergen_kernel"
    )
    ;;
  jupytext-sync)
    (
      cd "$SCRIPT_DIR" || exit 1
      # Run on any python or jupyter notebook files in the WeatherGenerator-private/notebooks directory
      uv run jupytext --set-formats ipynb,py:percent --sync  "$PRIVATE_REPO_PATH"/notebooks/*.ipynb "$PRIVATE_REPO_PATH"/notebooks/*.py
      echo "Jupytext sync completed."
    )
    ;;
  *)
    (
      # Automatically extract all options from the case statement
      options=$(sed -nE 's/^[[:space:]]*([a-zA-Z][a-zA-Z0-9_-]*)\).*/\1/p' "$0" | tr '\n' '|' | sed 's/|$//')
      echo "Usage: $0 {$options}"
      exit 1
    )
    ;;
esac
