from datetime import timedelta

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from weathergen.model.ssl_target_processing import iBOTPatchTargetProcessing


def test_ibot_sinkhorn_normalizes_each_token():
    logits = torch.tensor([[[0.2, 0.4], [0.5, -0.2]], [[0.6, 0.7], [-0.3, 0.1]]])
    processor = iBOTPatchTargetProcessing(2, teacher_style="sinkhorn_knopp")
    assignments = processor(logits)

    assert assignments.shape == logits.shape
    assert (assignments >= 0).all()
    torch.testing.assert_close(assignments.sum(dim=-1), torch.ones(2, 2))


def _check_distributed_assignments(rank, init_method):
    logits = torch.tensor([[[0.2, 0.4], [0.5, -0.2], [0.6, 0.7], [-0.3, 0.1]]])
    local_tokens = [slice(0, 1), slice(1, 4)][rank]
    processor = iBOTPatchTargetProcessing(2, teacher_style="sinkhorn_knopp")
    dist.init_process_group(
        "gloo", init_method=init_method, rank=rank, world_size=2, timeout=timedelta(seconds=30)
    )
    try:
        assignments = processor(logits[:, local_tokens])
    finally:
        dist.destroy_process_group()
    torch.testing.assert_close(assignments, processor(logits)[:, local_tokens])


@pytest.mark.skipif(not dist.is_gloo_available(), reason="requires the Gloo backend")
def test_ibot_sinkhorn_unequal_token_counts(tmp_path):
    mp.spawn(_check_distributed_assignments, args=((tmp_path / "store").as_uri(),), nprocs=2)
