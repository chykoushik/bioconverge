import numpy as np
import pandas as pd
import pytest

from bioconverge import dispersion_profiles, integrate, reference_deviations
from bioconverge.layer2 import FragilityAnalyzer


def test_dispersion_distinguishes_activity_and_preserves_missingness():
    reference = pd.DataFrame({"patient_id": ["a", "b", "c"], "x": [-1, 0, 1],
                              "y": [-1, 0, 1], "constant": [2, 2, 2]})
    target = pd.DataFrame({"patient_id": ["d", "e", "f"], "x": [1, 1, -1],
                           "y": [1, -1, np.nan], "constant": [2, 2, 2]})
    result = dispersion_profiles(target, reference=reference)
    assert result.activity.iloc[0] > result.activity.iloc[1] == 0
    assert result.convergence.iloc[0] == 1
    assert result.convergence.iloc[1] < 1
    assert np.isnan(result.convergence.iloc[2])
    assert result.attrs["constant_reference_scores"] == ["constant"]
    assert dispersion_profiles(target, reference=reference, directions={"y": -1}).convergence.iloc[1] == 1


def test_reference_detects_disrupted_negative_relationship():
    x = np.arange(10, dtype=float)
    reference = pd.DataFrame({"patient_id": x, "x": x, "y": -x + 0.2 * (x % 2)})
    target = pd.DataFrame({"patient_id": [11, 12], "x": [0, 9], "y": [0, 0]})
    result = reference_deviations(target, reference)
    assert (result.reference_correlation < 0).all()
    assert result.deviation.iloc[1] > result.deviation.iloc[0]


def test_opt_in_stability_is_reproducible_and_has_oob_counts(scores):
    settings = dict(n_bootstrap=8, stability_limit=None, resample_preprocessing=True, patient_stability=True)
    result = integrate(scores, **settings)
    assert result.stability()["attempted_bootstrap"] == 8
    actual = result.patient_stability()
    pd.testing.assert_frame_equal(actual, integrate(scores, **settings).patient_stability())
    observed = actual.loc[actual.oob_fits > 0].filter(like="assignment_frequency_")
    np.testing.assert_allclose(observed.sum(axis=1), 1)


def test_central_scaled_fragility_for_quadratic():
    class Predictor:
        def predict(self, x):
            return x[:, 0] ** 2

    analyzer = FragilityAnalyzer(Predictor(), np.array([[2.], [3.]]), central=True, feature_scales=[2])
    analyzer._compute_fragility()
    assert analyzer.fragility().fragility_score.to_list() == pytest.approx([8, 12])


def test_tied_dispersion_values_share_strata():
    reference = pd.DataFrame({"patient_id": ["a", "b", "c"], "x": [-1, 0, 1], "y": [-2., .5, 1.5]})
    target = pd.DataFrame({"patient_id": list("defgh"), "x": [0, 0, 1, 2, 3], "y": [0, 0, 0, 0, 0]})
    result = dispersion_profiles(target, reference=reference)
    assert result.stratum.iloc[0] == result.stratum.iloc[1]
    assert set(dispersion_profiles(reference).stratum) == {"convergent_low", "convergent_mid", "convergent_high"}
    single = dispersion_profiles(target.iloc[[0]], reference=reference)
    assert single.convergence.iloc[0] == 1
    assert single.stratum.iloc[0] == result.stratum.iloc[0]


@pytest.mark.parametrize("measurements", [(1., np.nan, 2.), (np.nan, np.nan, np.nan), (1., 2., 2.)])
def test_fixed_reference_dispersion_is_batch_invariant(measurements):
    reference = pd.DataFrame({"patient_id": list("abcd"), "x": [-2., -1., 1., 2.],
                              "y": [1., .1, -1., 2.], "constant": 2.})
    target = pd.DataFrame([("p", *measurements)], columns=reference.columns)
    batch = pd.concat([target, reference], ignore_index=True)
    single = dispersion_profiles(target, reference=reference)
    pd.testing.assert_frame_equal(single, dispersion_profiles(batch, reference=reference).iloc[:1])
    if any(np.isnan(measurements)):
        assert np.isnan(single.convergence.iloc[0])
    assert single.attrs["constant_reference_scores"] == ["constant"]


@pytest.mark.parametrize("direction", [-1, 1])
def test_deterministic_reference_relationship_is_reported(direction):
    x = np.arange(10, dtype=float)
    reference = pd.DataFrame({"patient_id": x, "x": x, "y": 3 + direction * x, "constant": 4.})
    target = pd.DataFrame({"patient_id": ["follows", "violates", "missing", "no_data"],
                           "x": [1., 1., 1., np.nan], "y": [3 + direction, 9., np.nan, np.nan],
                           "constant": [4., 4., 4., np.nan]})
    all_pairs = reference_deviations(target, reference)
    pair = all_pairs.query('score_a == "x" and score_b == "y"')
    assert list(pair.status) == ["deterministic_match", "deterministic_violation",
                                 "missing_target", "missing_target"]
    assert pair.deviation.isna().all()
    assert pair.residual.iloc[0] == pytest.approx(0)
    assert abs(pair.residual.iloc[1]) > 0
    assert "constant_reference" in set(all_pairs.status)
    for i in range(len(target)):
        single = reference_deviations(target.iloc[[i]], reference)
        subset = all_pairs[all_pairs.patient_id == target.patient_id.iloc[i]]
        pd.testing.assert_frame_equal(single, subset.reset_index(drop=True))


def test_reference_deviation_flags_small_nonzero_residual_spread():
    x = np.arange(10, dtype=float)
    reference = pd.DataFrame({"patient_id": x, "x": x, "y": x + 1e-8 * (x % 2)})
    target = pd.DataFrame({"patient_id": ["target"], "x": [1.], "y": [3.]})
    result = reference_deviations(target, reference).iloc[0]
    assert result.status == "unreliable_reference"
    assert np.isfinite(result.residual)
    assert np.isnan(result.deviation)
