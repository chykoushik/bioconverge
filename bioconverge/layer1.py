import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score
from sklearn.preprocessing import StandardScaler

from .validation import check_scores, validate_seed, InputValidationError, status


class ConcordanceAnalyzer:
    def __init__(self, df, patient_col):
        df, constants = check_scores(df, patient_col)
        self.statuses = {}
        self.diagnostics = {"constant_columns": constants, "missing_scores": df.drop(columns=patient_col).isna().sum().to_dict()}
        self.patient_col = patient_col
        self.patients = df[patient_col].values
        self.score_cols = [c for c in df.columns if c != patient_col]
        self.X = df[self.score_cols].apply(pd.to_numeric, errors="coerce").values
        self._concordance_df = None
        self._convergence_df = None
        self._archetypes_df = None
        self._stability_dict = None
        self._km_model = None
        self._scaler = None

    def fit(self, n_archetypes=3, n_bootstrap=1000, random_state=42, *, stability_limit=200, resample_preprocessing=False,
            patient_stability=False):
        validate_seed(random_state)
        if isinstance(n_bootstrap, bool) or not isinstance(n_bootstrap, (int, np.integer)) or n_bootstrap < 1:
            raise InputValidationError("n_bootstrap must be a positive integer")
        if stability_limit is not None and (
            isinstance(stability_limit, bool) or not isinstance(stability_limit, (int, np.integer))
            or stability_limit < 1
        ):
            raise InputValidationError("stability_limit must be a positive integer or None")
        if not isinstance(resample_preprocessing, bool) or not isinstance(patient_stability, bool):
            raise InputValidationError("stability switches must be boolean")
        frame = pd.DataFrame(self.X, columns=self.score_cols)
        frame.insert(0, self.patient_col, self.patients)
        check_scores(frame, self.patient_col, n_archetypes)
        self.random_state = int(random_state)
        self._compute_concordance(n_bootstrap, random_state)
        self._compute_convergence()
        self._compute_archetypes(n_archetypes, random_state)
        self._compute_stability(n_archetypes, n_bootstrap, random_state, stability_limit,
                                resample_preprocessing, patient_stability)
        self.statuses["archetypes"] = status("completed")
        return self

    def _compute_concordance(self, n_bootstrap, random_state):
        rng = np.random.default_rng(random_state)
        n = len(self.score_cols)
        rows = []
        for i in range(n):
            for j in range(i + 1, n):
                x = self.X[:, i]
                y = self.X[:, j]
                mask = np.isfinite(x) & np.isfinite(y)
                if mask.sum() < 5:
                    rows.append({
                        "score_a": self.score_cols[i],
                        "score_b": self.score_cols[j],
                        "spearman_rho": np.nan,
                        "ci_lo": np.nan,
                        "ci_hi": np.nan,
                        "n_patients": int(mask.sum()),
                        "n_bootstrap_valid": 0,
                        "reason": "fewer than five paired observations",
                    })
                    continue
                if np.ptp(x[mask]) == 0 or np.ptp(y[mask]) == 0:
                    rows.append({"score_a": self.score_cols[i], "score_b": self.score_cols[j],
                                 "spearman_rho": np.nan, "ci_lo": np.nan, "ci_hi": np.nan,
                                 "n_patients": int(mask.sum()), "n_bootstrap_valid": 0,
                                 "reason": "constant score"})
                    continue
                rho, _ = spearmanr(x[mask], y[mask])
                xm, ym = x[mask], y[mask]
                boot = []
                for _ in range(n_bootstrap):
                    idx = rng.integers(0, len(xm), size=len(xm))
                    if np.ptp(xm[idx]) == 0 or np.ptp(ym[idx]) == 0:
                        continue
                    rb, _ = spearmanr(xm[idx], ym[idx])
                    if np.isfinite(rb):
                        boot.append(rb)
                ci_lo = float(np.percentile(boot, 2.5)) if boot else np.nan
                ci_hi = float(np.percentile(boot, 97.5)) if boot else np.nan
                rows.append({
                    "score_a": self.score_cols[i],
                    "score_b": self.score_cols[j],
                    "n_bootstrap_valid": len(boot),
                    "reason": None if boot else "no valid bootstrap correlations",
                    "spearman_rho": float(rho),
                    "ci_lo": ci_lo,
                    "ci_hi": ci_hi,
                    "n_patients": int(mask.sum()),
                })
        self._concordance_df = pd.DataFrame(rows, columns=["score_a", "score_b", "spearman_rho", "ci_lo", "ci_hi", "n_patients", "n_bootstrap_valid", "reason"])
        self.statuses["concordance"] = status("completed" if rows else "unavailable", None if rows else "at least two scores required")

    def _compute_convergence(self):
        global_means = np.nanmean(self.X, axis=0)
        global_stds = np.nanstd(self.X, axis=0)
        global_stds[global_stds == 0] = 1.0
        patient_conv = []
        for p_idx in range(len(self.patients)):
            vals = self.X[p_idx]
            valid = ~np.isnan(vals)
            if valid.sum() < 2:
                patient_conv.append(np.nan)
                continue
            z = (vals[valid] - global_means[valid]) / global_stds[valid]
            mean_z = np.mean(z)
            std_z = np.std(z)
            conv = float(np.clip(1.0 - std_z / (abs(mean_z) + 1e-8), -1.0, 1.0))
            patient_conv.append(conv)

        conv_series = pd.Series(patient_conv)
        t33 = conv_series.quantile(0.33)
        t67 = conv_series.quantile(0.67)

        def _stratum(v):
            if pd.isna(v) or t33 == t67:
                return "unknown"
            if v >= t67:
                return "convergent_high"
            if v >= t33:
                return "convergent_mid"
            return "convergent_low"

        self.statuses["convergence_strata"] = status("unavailable" if pd.isna(t33) or t33 == t67 else "completed",
                                                     "insufficient variation in convergence thresholds" if pd.isna(t33) or t33 == t67 else None)
        self._convergence_df = pd.DataFrame({
            "patient_id": self.patients,
            "convergence_index": patient_conv,
            "stratum": [_stratum(v) for v in patient_conv],
        })

    def _fill_X(self):
        X_filled = self.X.copy()
        for j in range(X_filled.shape[1]):
            col = X_filled[:, j]
            med = np.nanmedian(col)
            col[np.isnan(col)] = med if not np.isnan(med) else 0.0
        return X_filled

    def _compute_archetypes(self, n_archetypes, random_state):
        X_filled = self._fill_X()
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X_filled)
        km = KMeans(n_clusters=n_archetypes, random_state=random_state, n_init=10)
        labels = km.fit_predict(X_scaled)
        self._km_model = km
        self._scaler = scaler
        self._archetypes_df = pd.DataFrame({
            "patient_id": self.patients,
            "archetype": labels,
        })

    def _compute_stability(self, n_archetypes, n_bootstrap, random_state, stability_limit=200,
                           resample_preprocessing=False, patient_stability=False):
        rng = np.random.default_rng(random_state)
        X_filled = self._fill_X()
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X_filled)
        base_labels = self._archetypes_df["archetype"].values
        n_iters = n_bootstrap if stability_limit is None else min(n_bootstrap, stability_limit)
        votes = np.zeros((len(X_scaled), n_archetypes), dtype=int)
        evaluated = np.zeros(len(X_scaled), dtype=int)
        self._patient_stability = None
        aris = []
        failures = []
        for _ in range(n_iters):
            idx = rng.integers(0, len(X_scaled), size=len(X_scaled))
            train, full = X_scaled[idx], X_scaled
            if resample_preprocessing:
                sample = pd.DataFrame(self.X[idx])
                medians = sample.median()
                if medians.isna().any():
                    failures.append("entirely missing bootstrap score")
                    continue
                train = sample.fillna(medians).to_numpy()
                full = np.where(np.isnan(self.X), medians.to_numpy(), self.X)
                bootstrap_scaler = StandardScaler().fit(train)
                train = bootstrap_scaler.transform(train)
                full = bootstrap_scaler.transform(full)
            if len(np.unique(train, axis=0)) < n_archetypes:
                failures.append("insufficient distinct bootstrap profiles")
                continue
            try:
                km2 = KMeans(n_clusters=n_archetypes, random_state=int(rng.integers(0, 2 ** 32 - 1)), n_init=3, max_iter=100)
                km2.fit(train)
                pred = km2.predict(full)
                if patient_stability:
                    from scipy.optimize import linear_sum_assignment
                    included = np.zeros(len(full), dtype=bool)
                    included[idx] = True
                    contingency = np.zeros((n_archetypes, n_archetypes), dtype=int)
                    np.add.at(contingency, (pred[included], base_labels[included]), 1)
                    rows, columns = linear_sum_assignment(-contingency)
                    mapping = np.empty(n_archetypes, dtype=int)
                    mapping[rows] = columns
                    held_out = np.flatnonzero(~included)
                    votes[held_out, mapping[pred[held_out]]] += 1
                    evaluated[held_out] += 1
                aris.append(adjusted_rand_score(base_labels, pred))
            except (ValueError, FloatingPointError) as e:
                failures.append(str(e))
        self._stability_dict = {
            "requested_bootstrap": int(n_bootstrap),
            "attempted_bootstrap": n_iters,
            "failed_bootstrap": len(failures),
            "failure_reasons": failures,
            "mean_ari": float(np.mean(aris)) if aris else np.nan,
            "std_ari": float(np.std(aris)) if aris else np.nan,
            "n_bootstrap": len(aris),
            "interpretation": "stable" if (aris and np.mean(aris) > 0.6) else "unstable" if aris else "unavailable",
        }

        if patient_stability:
            proportions = np.divide(votes, evaluated[:, None], out=np.full(votes.shape, np.nan),
                                    where=evaluated[:, None] > 0)
            self._patient_stability = pd.DataFrame(
                proportions, columns=[f"assignment_frequency_{i}" for i in range(n_archetypes)]
            )
            self._patient_stability.insert(0, "patient_id", self.patients)
            self._patient_stability["oob_fits"] = evaluated
            self._patient_stability["baseline_assignment_frequency"] = proportions[
                np.arange(len(base_labels)), base_labels
            ]
        self.statuses["stability"] = status("completed" if aris else "unavailable", None if aris else "no valid bootstrap fits")

    def concordance(self):
        return self._concordance_df

    def convergence(self):
        return self._convergence_df

    def discordance(self):
        if self._archetypes_df is None or self._convergence_df is None:
            return None
        merged = self._archetypes_df.merge(self._convergence_df, on="patient_id", validate="one_to_one")
        return merged[merged["stratum"] == "convergent_low"].copy().reset_index(drop=True)

    def archetypes(self):
        return self._archetypes_df

    def stability(self):
        return self._stability_dict
    def patient_stability(self):
        return getattr(self, "_patient_stability", None)
