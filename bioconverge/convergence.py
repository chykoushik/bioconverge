import numpy as np
import pandas as pd

from .validation import InputValidationError, check_scores


def _observed_profiles(profiles):
    for profile in profiles:
        yield profile[np.isfinite(profile)]


def dispersion_profiles(scores, patient_col="patient_id", *, reference=None, directions=None):
    frame, _ = check_scores(scores, patient_col, require_variation=False,
                            allow_empty_measurements=True)
    columns = frame.columns.drop(patient_col)
    fixed_reference = reference is not None
    reference, _ = check_scores(reference if fixed_reference else frame, patient_col)
    if set(reference.columns.drop(patient_col)) != set(columns):
        raise InputValidationError("reference score columns must match")
    directions = {} if directions is None else directions
    if not isinstance(directions, dict) or any(
        key not in columns or isinstance(value, bool) or value not in (-1, 1)
        for key, value in directions.items()
    ):
        raise InputValidationError("directions must map score names to -1 or 1")
    means = reference[columns].mean()
    scales = reference[columns].std(ddof=0)
    usable = scales.gt(0)
    columns = columns[usable]
    signs = np.array([directions.get(column, 1) for column in columns])
    profiles = ((frame[columns] - means[columns]) / scales[columns]).to_numpy() * signs
    rows = []
    for observed in _observed_profiles(profiles):
        activity = observed.mean() if len(observed) else np.nan
        if len(observed) < 2:
            rows.append((len(observed), activity, np.nan, np.nan, np.nan, np.nan))
            continue
        sd = observed.std()
        mad = np.abs(observed - activity).mean()
        i, j = np.triu_indices(len(observed), 1)
        pairwise = np.abs(observed[i] - observed[j]).mean()
        rows.append((len(observed), activity, sd, mad, pairwise, 1 / (1 + sd)))
    result = pd.DataFrame(rows, columns=["n_scores", "activity", "sd", "mean_absolute_deviation",
                                         "mean_pairwise_difference", "convergence"])
    result.insert(0, "patient_id", frame[patient_col].to_numpy())
    convergence = result.convergence
    labels = pd.Series("unknown", index=result.index)
    reference_convergence = convergence
    if fixed_reference:
        ref_profiles = ((reference[columns] - means[columns]) / scales[columns]).to_numpy() * signs
        reference_convergence = pd.Series([1 / (1 + row.std()) for row in _observed_profiles(ref_profiles)
                                           if len(row) >= 2], dtype=float)
    counts = reference_convergence.value_counts().sort_index()
    if len(counts) >= 3:
        fractions = counts.cumsum().to_numpy() / counts.sum()
        low = np.abs(fractions[:-2] - 1 / 3).argmin()
        mid = low + 1 + np.abs(fractions[low + 1:-1] - 2 / 3).argmin()
        labels.loc[convergence <= counts.index[low]] = "convergent_low"
        labels.loc[(convergence > counts.index[low]) & (convergence <= counts.index[mid])] = "convergent_mid"
        labels.loc[convergence > counts.index[mid]] = "convergent_high"
    result["stratum"] = labels
    result.attrs["constant_reference_scores"] = usable.index[~usable].tolist()
    result.attrs["stratum_counts"] = labels.value_counts().to_dict()
    return result


def reference_deviations(scores, reference, patient_col="patient_id", *, min_pairs=8):
    frame, _ = check_scores(scores, patient_col, require_variation=False,
                            allow_empty_measurements=True)
    reference, _ = check_scores(reference, patient_col, require_variation=False)
    columns = frame.columns.drop(patient_col)
    if set(reference.columns.drop(patient_col)) != set(columns):
        raise InputValidationError("reference score columns must match")
    if isinstance(min_pairs, bool) or not isinstance(min_pairs, (int, np.integer)) or min_pairs < 3:
        raise InputValidationError("min_pairs must be an integer of at least three")
    rows = []
    for i, left in enumerate(columns):
        for right in columns[i + 1:]:
            pair = [left, right]
            paired = reference[pair].dropna().to_numpy()
            values = frame[pair].to_numpy()
            missing = np.isnan(values).any(axis=1)
            residual = np.full(len(frame), np.nan)
            deviation = residual.copy()
            rho = np.nan
            if len(paired) < min_pairs:
                state = "insufficient_reference"
            else:
                center = paired.mean(axis=0)
                scale = paired.std(axis=0)
                if (scale == 0).any():
                    state = "constant_reference"
                else:
                    normalized = (paired - center) / scale
                    rho = np.mean(normalized[:, 0] * normalized[:, 1])
                    state = "unreliable_reference"
                    if abs(rho) >= np.finfo(float).eps:
                        direction = np.sign(rho)
                        spread = (normalized[:, 0] - direction * normalized[:, 1]).std(ddof=1)
                        target = (values - center) / scale
                        residual = target[:, 0] - direction * target[:, 1]
                        tolerance = 8 * np.finfo(float).eps * np.maximum(1, np.abs(target).max(axis=1))
                        if spread <= 8 * np.finfo(float).eps:
                            state = np.where(np.abs(residual) <= tolerance, "deterministic_match",
                                             "deterministic_violation")
                        elif spread > np.sqrt(np.finfo(float).eps):
                            deviation = np.abs(residual) / spread
                            state = "estimable"
            rows.append(pd.DataFrame({"patient_id": frame[patient_col], "score_a": left,
                                      "score_b": right, "reference_correlation": rho,
                                      "reference_pairs": len(paired), "deviation": deviation,
                                      "residual": residual, "status": np.where(missing, "missing_target", state)}))
    output_columns = ["patient_id", "score_a", "score_b", "reference_correlation", "reference_pairs",
                      "deviation", "residual", "status"]
    return pd.concat(rows, ignore_index=True) if rows else pd.DataFrame(columns=output_columns)
