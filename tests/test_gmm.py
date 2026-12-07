"""Tests for the Gaussian mixture prediction head and its negative log-likelihood loss."""

import math

import torch

from weathergen.model.engines import GMMPredictionHead
from weathergen.model.parametrised_prob_dist import DiagonalGaussianMixture
from weathergen.train.loss_modules.loss_functions import gmm_nll


def _random_gmm(num_components: int, num_points: int, num_channels: int, seed: int = 0):
    gen = torch.Generator().manual_seed(seed)
    logits = torch.randn(num_components, num_points, generator=gen)
    means = torch.randn(num_components, num_points, num_channels, generator=gen)
    raw_stds = torch.randn(num_components, num_points, num_channels, generator=gen)
    params = DiagonalGaussianMixture.pack(logits, means, raw_stds, min_std=1e-3)
    return params, torch.randn(num_points, num_channels, generator=gen)


def _reference_nll(params: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """-log p(target) per point, via torch.distributions."""
    gmm = DiagonalGaussianMixture(params)
    mix = torch.distributions.Categorical(logits=gmm.log_weights.T)
    comp = torch.distributions.Independent(
        torch.distributions.Normal(gmm.means.transpose(0, 1), gmm.stds.transpose(0, 1)), 1
    )
    return -torch.distributions.MixtureSameFamily(mix, comp).log_prob(target)


def test_pack_is_valid():
    params, _ = _random_gmm(4, 10, 3)
    gmm = DiagonalGaussianMixture(params)
    assert params.shape == (4, 10, 7)
    torch.testing.assert_close(gmm.log_weights.exp().sum(0), torch.ones(10))
    assert (gmm.stds >= 1e-3).all()


def test_nll_matches_reference():
    params, target = _random_gmm(4, 50, 5)
    loss, loss_chs = gmm_nll(target, params)
    torch.testing.assert_close(loss, _reference_nll(params, target).mean() / 5)
    assert loss_chs.shape == (5,)


def test_nll_single_gaussian_per_channel():
    """K = 1: the marginal per-channel NLLs sum to the joint NLL."""
    params, target = _random_gmm(1, 20, 3)
    loss, loss_chs = gmm_nll(target, params)
    gmm = DiagonalGaussianMixture(params)
    expected = (
        0.5 * math.log(2 * math.pi)
        + torch.log(gmm.stds[0])
        + 0.5 * ((target - gmm.means[0]) / gmm.stds[0]) ** 2
    )
    torch.testing.assert_close(loss_chs, expected.mean(0))
    torch.testing.assert_close(loss, expected.sum(-1).mean() / 3)


def test_nll_marginalizes_missing_channels():
    params, target = _random_gmm(3, 8, 4)
    target[2, 1] = torch.nan
    loss, loss_chs = gmm_nll(target, params)
    assert torch.isfinite(loss) and torch.isfinite(loss_chs).all()

    # point 2 contributes the NLL of the marginal over channels 0, 2, 3
    keep = [0, 2, 3]
    marginal = params[:, 2:3][..., [0, *[1 + c for c in keep], *[5 + c for c in keep]]]
    nll_2 = _reference_nll(marginal, target[2:3, keep])
    others = _reference_nll(params[:, [0, 1, 3, 4, 5, 6, 7]], target[[0, 1, 3, 4, 5, 6, 7]])
    torch.testing.assert_close(loss, (others.sum() + nll_2.sum()) / 8 / 4)


def test_nll_weights():
    params, target = _random_gmm(2, 6, 3)
    weights_points = torch.rand(6)
    loss, _ = gmm_nll(target, params, weights_points=weights_points)
    torch.testing.assert_close(loss, (_reference_nll(params, target) * weights_points).mean() / 3)
    # channel weights of one are the unweighted likelihood
    loss_w1, _ = gmm_nll(target, params, weights_channels=torch.ones(3))
    torch.testing.assert_close(loss_w1, gmm_nll(target, params)[0])


def test_gmm_head_shapes_and_gradients():
    head = GMMPredictionHead(16, 3, num_layers=2, num_components=4, stream_name="s", min_std=1e-3)
    toks = torch.randn(11, 16)
    params = head(toks)
    assert params.shape == (4, 11, 7)
    pred = head.point_prediction(params)
    assert pred.shape == (1, 11, 3)
    torch.testing.assert_close(pred[0], DiagonalGaussianMixture(params).mean())

    loss, _ = gmm_nll(torch.randn(11, 3), params)
    loss.backward()
    assert all(p.grad is not None for p in head.parameters())
