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


def test_url_and_home_entries_in_data_paths(public_setup, monkeypatch, tmp_path):
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    public_setup.parent.mkdir(parents=True)
    public_setup.write_text(
        "path_shared_working_dir: work\n"
        "data_paths: [https://example.org/data, s3://bucket/data, '~/data', datasets]\n"
    )

    private_cf = config._load_private_conf()

    repo_root = public_setup.parent.resolve()
    assert list(private_cf.data_paths) == [
        "https://example.org/data",
        "s3://bucket/data",
        str(tmp_path / "home" / "data"),
        str(repo_root / "datasets"),
    ]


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
