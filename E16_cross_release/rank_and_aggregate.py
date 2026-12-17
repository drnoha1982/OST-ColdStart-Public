"""Tie-aware E16 rank metrics and stored-rank aggregation.
Inputs are separately obtained, source-rights-cleared research artifacts.
This is not an end-to-end retraining or temporal validation workflow.
"""
import argparse
import numpy as np
import pandas as pd

METRICS = ["expected_rr", "expected_hits10", "rank_percentile"]

def rank_metrics(scores, target_index, excluded_indices=()):
    scores = np.asarray(scores, dtype=float)
    mask = np.ones(len(scores), dtype=bool)
    mask[np.asarray(list(excluded_indices), dtype=int)] = False
    if not mask[target_index]:
        raise ValueError("Target excluded")
    v = scores[target_index]
    q = scores[mask]
    if len(q) < 2 or not np.isfinite(q).all():
        raise ValueError("Invalid candidate scores")
    greater = int(np.count_nonzero(q > v))
    ties = int(np.count_nonzero(q == v))
    midrank = greater + (ties + 1) / 2
    return dict(expected_rr=np.mean(1.0 / np.arange(greater+1, greater+ties+1)),
                expected_hits10=max(0, min(10-greater, ties))/ties,
                rank_percentile=1-(midrank-1)/(len(q)-1))

def aggregate(ranks, eligibility):
    assert len(ranks) == 1840
    assert not ranks.duplicated(["model","seed","pair_index"]).any()
    assert ranks.groupby("model").size().eq(230).all()
    assert ranks.groupby("model").pair_index.nunique().eq(143).all()
    assert ranks.groupby(["pair_index","seed"]).candidate_count.nunique().eq(1).all()
    h = np.r_[0., np.cumsum(1./np.arange(1, int(ranks.candidate_count.max())+1))]
    g, t = ranks.greater.to_numpy(int), ranks.ties.to_numpy(int)
    ranks = ranks.copy()
    ranks["expected_rr"] = (h[g+t]-h[g])/t
    ranks["expected_hits10"] = np.clip(10-g, 0, t)/t
    ranks["rank_percentile"] = 1-(g+(t+1)/2-1)/(ranks.candidate_count-1)
    pair = ranks.groupby(["model","pair_index"], as_index=False)[METRICS].mean()
    assert len(eligibility) == 334 and eligibility.pair_index.is_unique
    eligible = set(eligibility.loc[~(eligibility.audit_status.str.startswith("EXCLUDED") |
                                    eligibility.audit_status.eq("HOLD_PRIOR_SCOPE_REVIEW")), "pair_index"])
    sub = pair[pair.pair_index.isin(eligible)]
    assert sub.groupby("model").size().eq(111).all()
    a = pair.groupby("model")[METRICS].mean()
    b = sub.groupby("model")[METRICS].mean()
    out = a.join(b, rsuffix="_sensitivity").sort_values("expected_rr", ascending=False)
    out["all_pairs"] = 143
    out["sensitivity_pairs"] = 111
    return out

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("rank_records", help="Pair-model-seed rank CSV with candidate_count, greater, ties")
    parser.add_argument("eligibility", help="334-row CSV with pair_index and audit_status, mapped using exact source/type IDs")
    parser.add_argument("--out", default="E16_recalculated.csv")
    args = parser.parse_args()
    aggregate(pd.read_csv(args.rank_records), pd.read_csv(args.eligibility)).to_csv(args.out)
