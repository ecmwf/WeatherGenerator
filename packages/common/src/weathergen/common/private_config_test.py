"""
Tests for locating and loading the private config (config._load_private_conf) and the HPC
platform script (paths.get_platform_env_script).

The public_setup fixture moves the repository root to tmp_path/WeatherGenerator, so the
private repository is looked up at tmp_path/WeatherGenerator-private, and unsets
WEATHERGEN_PRIVATE_CONF and WEATHERGEN_PRIVATE_REPO_PATH.
"""

import sys

import pytest

import weathergen.common.config as config
import weathergen.common.paths as paths
import weathergen.common.platform_env as platform_env


def write_private_conf(path, working_dir="shared_working_dir"):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        f"path_shared_working_dir: {working_dir}\ndata_paths: [datasets, /absolute/data]\n"
    )
    return path


def write_platform_env_script(private_repo, hpc_conf):
    """Write an executable hpc/platform-env.py that selects hpc_conf as the HPC config."""
    script = private_repo / "hpc" / "platform-env.py"
    script.parent.mkdir(parents=True)
    script.write_text(
        f"#!{sys.executable}\n"
        "import sys\n"
        f"print({{'hpc': 'testhpc', 'hpc-config': {str(hpc_conf)!r}}}[sys.argv[1]])\n"
    )
    script.chmod(0o755)
    return script


@pytest.fixture
def public_setup(monkeypatch, tmp_path):
    """Public setup: no HPC platform config, no WEATHERGEN_PRIVATE_CONF, a temporary repo root."""
    monkeypatch.delenv("WEATHERGEN_PRIVATE_CONF", raising=False)
    monkeypatch.delenv("WEATHERGEN_PRIVATE_REPO_PATH", raising=False)
    monkeypatch.setattr(paths, "_REPO_ROOT", tmp_path / "WeatherGenerator")
    local_conf = tmp_path / "WeatherGenerator" / "private_config.yaml"
    monkeypatch.setattr(config, "_LOCAL_PRIVATE_CONFIG_PTH", local_conf)
    config._get_shared_wg_path.cache_clear()
    platform_env.get_platform_env.cache_clear()
    yield local_conf
    config._get_shared_wg_path.cache_clear()
    platform_env.get_platform_env.cache_clear()


def test_public_setup_loads_repo_root_conf(public_setup):
    write_private_conf(public_setup)

    private_cf = config._load_private_conf()

    repo_root = public_setup.parent.resolve()
    assert private_cf.path_shared_working_dir == str(repo_root / "shared_working_dir")
    assert list(private_cf.data_paths) == [str(repo_root / "datasets"), "/absolute/data"]


def test_env_var_takes_precedence_over_local_conf(public_setup, monkeypatch, tmp_path):
    write_private_conf(public_setup)
    env_conf = write_private_conf(tmp_path / "env" / "conf.yml", working_dir="/env/work")
    monkeypatch.setenv("WEATHERGEN_PRIVATE_CONF", str(env_conf))

    assert config._load_private_conf().path_shared_working_dir == "/env/work"


def test_explicit_path_takes_precedence_over_env_var(public_setup, monkeypatch, tmp_path):
    env_conf = write_private_conf(tmp_path / "env.yml", working_dir="/env/work")
    explicit_conf = write_private_conf(tmp_path / "explicit.yml", working_dir="/explicit/work")
    monkeypatch.setenv("WEATHERGEN_PRIVATE_CONF", str(env_conf))

    private_cf = config._load_private_conf(explicit_conf)

    assert private_cf.path_shared_working_dir == "/explicit/work"


def test_missing_explicit_path_raises(public_setup, tmp_path):
    write_private_conf(public_setup)

    with pytest.raises(FileNotFoundError):
        config._load_private_conf(tmp_path / "missing.yml")


def test_no_private_conf_raises(public_setup):
    with pytest.raises(FileNotFoundError):
        config._load_private_conf()


def test_legacy_data_path_keys_become_data_paths(public_setup):
    public_setup.parent.mkdir(parents=True)
    public_setup.write_text("path_shared_working_dir: /work\ndata_path_anemoi: datasets\n")

    private_cf = config._load_private_conf()

    assert list(private_cf.data_paths) == [str(public_setup.parent.resolve() / "datasets")]


def test_platform_env_in_public_setup(public_setup):
    assert paths.get_platform_env_script() is None

    with pytest.raises(FileNotFoundError):
        platform_env.get_platform_env()


def test_platform_env_script_in_private_repo(public_setup):
    private_repo = public_setup.parent.parent / "WeatherGenerator-private"
    private_repo.mkdir()

    assert paths.get_platform_env_script() == private_repo.resolve() / "hpc" / "platform-env.py"


def test_wrong_private_repo_env_var_raises(public_setup, monkeypatch, tmp_path):
    monkeypatch.setenv("WEATHERGEN_PRIVATE_REPO_PATH", str(tmp_path / "missing"))

    with pytest.raises(FileNotFoundError):
        paths.get_platform_env_script()


def test_private_conf_without_shared_working_dir(public_setup):
    public_setup.parent.mkdir(parents=True)
    public_setup.write_text("data_paths: [datasets]\n")

    private_cf = config._load_private_conf()

    assert private_cf.get("path_shared_working_dir") is None
    assert list(private_cf.data_paths) == [str(public_setup.parent.resolve() / "datasets")]


def test_stale_private_repo_env_var_ignored_with_explicit_conf(public_setup, monkeypatch, tmp_path):
    monkeypatch.setenv("WEATHERGEN_PRIVATE_REPO_PATH", str(tmp_path / "missing"))
    explicit_conf = write_private_conf(tmp_path / "explicit.yml", working_dir="/explicit/work")

    assert config._load_private_conf(explicit_conf).path_shared_working_dir == "/explicit/work"


def test_stale_private_repo_env_var_ignored_with_conf_env_var(public_setup, monkeypatch, tmp_path):
    monkeypatch.setenv("WEATHERGEN_PRIVATE_REPO_PATH", str(tmp_path / "missing"))
    env_conf = write_private_conf(tmp_path / "env.yml", working_dir="/env/work")
    monkeypatch.setenv("WEATHERGEN_PRIVATE_CONF", str(env_conf))

    assert config._load_private_conf().path_shared_working_dir == "/env/work"


def test_platform_env_conf_takes_precedence_over_local_conf(public_setup, tmp_path):
    write_private_conf(public_setup)
    hpc_conf = write_private_conf(tmp_path / "hpc" / "conf.yml", working_dir="/hpc/work")
    write_platform_env_script(tmp_path / "WeatherGenerator-private", hpc_conf)

    assert config._load_private_conf().path_shared_working_dir == "/hpc/work"


def test_private_repo_without_platform_env_falls_back_to_local_conf(public_setup, tmp_path):
    write_private_conf(public_setup)
    (tmp_path / "WeatherGenerator-private").mkdir()

    private_cf = config._load_private_conf()

    assert private_cf.path_shared_working_dir == str(
        public_setup.parent.resolve() / "shared_working_dir"
    )


def test_relative_paths_in_explicit_conf_are_relative_to_its_directory(public_setup, tmp_path):
    explicit_conf = write_private_conf(tmp_path / "elsewhere" / "conf.yml", working_dir="work")

    private_cf = config._load_private_conf(explicit_conf)

    conf_dir = explicit_conf.parent.resolve()
    assert private_cf.path_shared_working_dir == str(conf_dir / "work")
    assert list(private_cf.data_paths) == [str(conf_dir / "datasets"), "/absolute/data"]


def test_relative_paths_in_env_var_conf_are_relative_to_its_directory(
    public_setup, monkeypatch, tmp_path
):
    env_conf = write_private_conf(tmp_path / "env" / "conf.yml", working_dir="work")
    monkeypatch.setenv("WEATHERGEN_PRIVATE_CONF", str(env_conf))

    private_cf = config._load_private_conf()

    conf_dir = env_conf.parent.resolve()
    assert private_cf.path_shared_working_dir == str(conf_dir / "work")
    assert list(private_cf.data_paths) == [str(conf_dir / "datasets"), "/absolute/data"]
