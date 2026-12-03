import pytest
import torch
from omegaconf import OmegaConf
from torch import nn

from weathergen.train.teacher_utils import load_encoder_from_checkpoint


@pytest.mark.parametrize(
    ("location", "mini_epoch", "suffix"),
    [("shared", None, "latest"), ("exact", -1, "latest"), ("parent", 42, "chkpt00042")],
)
def test_teacher_checkpoint_directory(tmp_path, monkeypatch, location, mini_epoch, suffix):
    run_id = "teacher01"
    private_config = tmp_path / "private.yaml"
    monkeypatch.setenv("WEATHERGEN_PRIVATE_REPO_PATH", str(tmp_path))
    monkeypatch.setenv("WEATHERGEN_PRIVATE_CONF", str(private_config))
    cf = OmegaConf.create({})
    if location == "shared":
        run_dir = tmp_path / "models" / run_id
        OmegaConf.save({"path_shared_working_dir": str(tmp_path)}, private_config)
    elif location == "exact":
        run_dir = tmp_path / "exported-checkpoint"
        OmegaConf.save({"full_model_path": str(run_dir)}, private_config)
    else:
        # An explicit parent must work even when the private config file is missing.
        cf.model_path = str(tmp_path)
        run_dir = tmp_path / run_id

    run_dir.mkdir(parents=True)
    model = nn.Module()
    model.encoder = nn.Linear(1, 1, bias=False)
    weight = torch.full((1, 1), 42.0)
    torch.save({"encoder.weight": weight}, run_dir / f"{run_id}_{suffix}.chkpt")

    load_encoder_from_checkpoint(model, cf, run_id, mini_epoch, "cpu")

    torch.testing.assert_close(model.encoder.weight, weight)
