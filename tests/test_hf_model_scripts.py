"""
Tests of scripts/download_experiment.py (--source hf) and scripts/upload_model_hf.py.

The scripts are loaded from their paths. huggingface_hub is replaced by a mock, and boto3,
botocore and certifi by empty modules if they are not installed, so that no network access is
needed. Fake downloads write files of a given size into local_dir and a .cache folder, as
hf_hub_download does.
"""

import importlib.util
import sys
import types
from pathlib import Path
from unittest import mock

import pytest

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
RUN_ID = "abc123"
REPO_ID = "org/models"


def _load(monkeypatch, name, hub):
    monkeypatch.setitem(sys.modules, "huggingface_hub", hub)
    stubbed = importlib.util.find_spec("boto3") is None
    for module in ("boto3", "certifi", "botocore", "botocore.config"):
        if stubbed:
            stub = types.ModuleType(module)
            stub.UNSIGNED = stub.Config = None
            monkeypatch.setitem(sys.modules, module, stub)
    spec = importlib.util.spec_from_file_location(name, SCRIPTS / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _hub(remote_sizes, local_sizes=None):
    """Mock huggingface_hub with the given {path_in_repo: size} remote files."""
    hub = types.ModuleType("huggingface_hub")
    hub.CommitOperationAdd = mock.Mock(side_effect=lambda **kw: types.SimpleNamespace(**kw))
    api = mock.Mock()
    api.get_paths_info.side_effect = lambda repo, paths, **kw: [
        types.SimpleNamespace(path=p, size=remote_sizes[p]) for p in paths if p in remote_sizes
    ]
    api.list_repo_files.return_value = list(remote_sizes)
    api.whoami.return_value = {"name": "tester"}
    hub.HfApi = mock.Mock(return_value=api)

    def fake_download(repo_id, filename, local_dir):
        target = Path(local_dir) / filename
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(b"x" * remote_sizes[filename])
        cache = Path(local_dir) / ".cache" / "huggingface"
        cache.mkdir(parents=True, exist_ok=True)
        return str(target)

    hub.hf_hub_download = mock.Mock(side_effect=fake_download)
    return hub, api


def _remote(epoch_id="latest"):
    return {
        f"{RUN_ID}/model_{RUN_ID}_{epoch_id}.json": 5,
        f"{RUN_ID}/{RUN_ID}_{epoch_id}.chkpt": 7,
    }


def test_hf_download_installs_files_and_leaves_no_cache(monkeypatch, tmp_path):
    hub, _ = _hub(_remote())
    script = _load(monkeypatch, "download_experiment", hub)
    script._download_hf(RUN_ID, None, REPO_ID, tmp_path)
    run_dir = tmp_path / RUN_ID
    assert sorted(p.name for p in run_dir.iterdir()) == [
        f"{RUN_ID}_latest.chkpt",
        f"model_{RUN_ID}_latest.json",
    ]
    assert not (tmp_path / ".cache").exists()
    assert not (run_dir / ".cache").exists()


def test_hf_download_keeps_preexisting_cache_folder(monkeypatch, tmp_path):
    (tmp_path / ".cache" / "huggingface").mkdir(parents=True)
    hub, _ = _hub(_remote())
    script = _load(monkeypatch, "download_experiment", hub)
    script._download_hf(RUN_ID, None, REPO_ID, tmp_path)
    assert (tmp_path / ".cache" / "huggingface").is_dir()


def test_hf_download_refuses_to_overwrite_different_file(monkeypatch, tmp_path):
    hub, _ = _hub(_remote())
    script = _load(monkeypatch, "download_experiment", hub)
    run_dir = tmp_path / RUN_ID
    run_dir.mkdir()
    existing = run_dir / f"{RUN_ID}_latest.chkpt"
    existing.write_bytes(b"local")
    with pytest.raises(FileExistsError, match="Refusing to overwrite"):
        script._download_hf(RUN_ID, None, REPO_ID, tmp_path)
    assert existing.read_bytes() == b"local"
    assert not [p for p in run_dir.iterdir() if p.name.startswith(".hf")]


def test_hf_download_skips_file_with_matching_size(monkeypatch, tmp_path):
    hub, _ = _hub(_remote())
    script = _load(monkeypatch, "download_experiment", hub)
    script._download_hf(RUN_ID, None, REPO_ID, tmp_path)
    hub.hf_hub_download.reset_mock()
    script._download_hf(RUN_ID, None, REPO_ID, tmp_path)
    hub.hf_hub_download.assert_not_called()


def test_hf_download_missing_latest_lists_available_checkpoints(monkeypatch, tmp_path):
    hub, _ = _hub(_remote("chkpt00003"))
    script = _load(monkeypatch, "download_experiment", hub)
    with pytest.raises(FileNotFoundError, match="--mini-epoch") as err:
        script._download_hf(RUN_ID, None, REPO_ID, tmp_path)
    assert f"{RUN_ID}_chkpt00003.chkpt" in str(err.value)
    hub.hf_hub_download.assert_not_called()


def test_hf_download_selects_mini_epoch(monkeypatch, tmp_path):
    hub, _ = _hub(_remote("chkpt00003"))
    script = _load(monkeypatch, "download_experiment", hub)
    script._download_hf(RUN_ID, 3, REPO_ID, tmp_path)
    assert (tmp_path / RUN_ID / f"{RUN_ID}_chkpt00003.chkpt").is_file()


def test_download_epoch_is_alias_of_mini_epoch(monkeypatch, tmp_path):
    hub, _ = _hub(_remote("chkpt00003"))
    script = _load(monkeypatch, "download_experiment", hub)
    argv = ["x", "--source", "hf", "--run-id", RUN_ID, "--epoch", "3", "--output-dir"]
    monkeypatch.setattr(sys, "argv", [*argv, str(tmp_path)])
    script.main()
    assert (tmp_path / RUN_ID / f"{RUN_ID}_chkpt00003.chkpt").is_file()


def _local_model_dir(tmp_path, epoch_id):
    model_dir = tmp_path / "models"
    model_dir.mkdir()
    (model_dir / f"model_{RUN_ID}_{epoch_id}.json").write_text("{}")
    (model_dir / f"{RUN_ID}_{epoch_id}.chkpt").write_bytes(b"abc")
    return model_dir


def test_upload_missing_latest_lists_local_checkpoints(monkeypatch, tmp_path):
    hub, _ = _hub({})
    script = _load(monkeypatch, "upload_model_hf", hub)
    model_dir = _local_model_dir(tmp_path, "chkpt00002")
    with pytest.raises(FileNotFoundError, match="--mini-epoch") as err:
        script.get_model_files(model_dir, RUN_ID, None)
    assert f"{RUN_ID}_chkpt00002.chkpt" in str(err.value)
    assert len(script.get_model_files(model_dir, RUN_ID, 2)) == 2


def test_upload_commits_both_files_without_creating_repo(monkeypatch, tmp_path):
    hub, api = _hub({})
    script = _load(monkeypatch, "upload_model_hf", hub)
    model_dir = _local_model_dir(tmp_path, "latest")
    argv = ["x", "--run-id", RUN_ID, "--repo-id", REPO_ID, "--model-dir", str(model_dir)]
    monkeypatch.setattr(sys, "argv", argv)
    script.main()
    api.create_repo.assert_not_called()
    api.create_commit.assert_called_once()
    kwargs = api.create_commit.call_args.kwargs
    assert kwargs["repo_id"] == REPO_ID
    assert sorted(op.path_in_repo for op in kwargs["operations"]) == [
        f"{RUN_ID}/{RUN_ID}_latest.chkpt",
        f"{RUN_ID}/model_{RUN_ID}_latest.json",
    ]


def test_upload_without_token_fails_before_commit(monkeypatch, tmp_path):
    hub, api = _hub({})
    api.whoami.side_effect = OSError("no token found")
    script = _load(monkeypatch, "upload_model_hf", hub)
    model_dir = _local_model_dir(tmp_path, "latest")
    argv = ["x", "--run-id", RUN_ID, "--model-dir", str(model_dir)]
    monkeypatch.setattr(sys, "argv", argv)
    with pytest.raises(OSError, match="no token"):
        script.main()
    api.create_commit.assert_not_called()


def test_upload_dry_run_does_not_touch_hub(monkeypatch, tmp_path):
    hub, api = _hub({})
    script = _load(monkeypatch, "upload_model_hf", hub)
    model_dir = _local_model_dir(tmp_path, "latest")
    argv = ["x", "--run-id", RUN_ID, "--model-dir", str(model_dir), "--dry-run"]
    monkeypatch.setattr(sys, "argv", argv)
    script.main()
    api.whoami.assert_not_called()
    api.create_commit.assert_not_called()
