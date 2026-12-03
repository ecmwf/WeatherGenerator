import numpy as np
import pytest
import xarray as xr

from weathergen.evaluate.scores.score import Scores, VerifiedData, get_score


def ensemble_data(member_dim):
    prediction = xr.DataArray([[1.0, 2.0], [3.0, 4.0]], dims=[member_dim, "ipoint"])
    truth = xr.DataArray([0.0, 1.0], dims="ipoint")
    return VerifiedData(prediction, truth, None, None, None)


@pytest.mark.parametrize("member_dim", ["ens", "member"])
@pytest.mark.parametrize(
    "score, expected", [("spread", np.sqrt(2)), ("ssr", np.sqrt(3) / 2), ("crps", 1.5)]
)
def test_default_ensemble_reduction(score, expected, member_dim):
    data = ensemble_data(member_dim)
    actual = get_score(data, score, ens_dim=member_dim)
    explicit = get_score(data, score, ens_dim=member_dim, agg_dims=["ipoint"])
    xr.testing.assert_allclose(actual, explicit)
    assert actual.dims == ()
    assert actual.item() == pytest.approx(expected)


def test_reuse_all_dimensions_across_scores():
    data = ensemble_data("ens")
    scorer = Scores()
    assert scorer.get_score(data, "mse").item() == pytest.approx(5.0)
    assert scorer.get_score(data, "spread").item() == pytest.approx(np.sqrt(2))
    assert scorer.get_score(data, "mse").item() == pytest.approx(5.0)


def test_default_rank_histogram_keeps_rank_bins():
    result = get_score(ensemble_data("ens"), "rank_histogram", parameters={"add_noise": False})
    assert result.dims == ("rank_bin",)
    np.testing.assert_allclose(result.values, [1.0, 0.0, 0.0])


def test_explicit_reduction_preserves_other_dimensions():
    data = ensemble_data("member")
    preds = xr.concat([data.prediction, 2 * data.prediction], dim="step")
    data = VerifiedData(preds, data.ground_truth, None, None, None)
    spread = get_score(data, "spread", agg_dims="ipoint", ens_dim="member")
    assert spread.dims == ("step",)
    np.testing.assert_allclose(spread, np.sqrt([2.0, 8.0]))


def test_registered_metric_uses_scorer_subclass():
    class CustomScores(Scores):
        def custom_spread(self, p, gt):
            return 2 * self.calc_spread(p)

    scorer = CustomScores()
    scorer.prob_metrics_dict["double_spread"] = scorer.custom_spread
    result = scorer.get_score(ensemble_data("ens"), "double_spread")
    assert result.item() == pytest.approx(2 * np.sqrt(2))
