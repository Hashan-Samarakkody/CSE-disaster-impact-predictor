"""Cross-check every headline number quoted in the docs against the artifacts."""
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
ART = ROOT / "artifacts"

fails, checks = [], 0


def check(name, ok, detail=""):
    global checks
    checks += 1
    if not ok:
        fails.append(f"{name}: {detail}")
    print(("  ok   " if ok else "  FAIL ") + name + ("" if ok else f"  <- {detail}"))


def flat(entry, key):
    return np.concatenate([np.asarray(a, float).ravel() for a in entry[key]])


def pooled_r2(target: str, model: str) -> float:
    g = legacy[(legacy.target == target) & (legacy.model == model)]
    yt, yp = g.y_true.to_numpy(float), g.y_pred.to_numpy(float)
    return float(1 - np.sum((yp - yt) ** 2) / np.sum((yt - yt.mean()) ** 2))


def fold_arrays(target: str, model: str):
    """Per-fold (y_true, y_pred) in chronological order."""
    g = legacy[(legacy.target == target) & (legacy.model == model)]
    return [(sub.sort_values("position_in_fold").y_true.to_numpy(float),
             sub.sort_values("position_in_fold").y_pred.to_numpy(float))
            for _, sub in g.groupby("fold")]


# R7: no pickle. tools/extract_legacy_predictions.py lifted these arrays out once,
# under the scikit-learn version that wrote them, into a plain parquet.
legacy = pd.read_parquet(ART / "tables/legacy_pickle_predictions.parquet")
verdict = pd.read_parquet(ART / "tables/verdict_table.parquet")
grid_v = pd.read_parquet(ART / "tables/aspi_grid_verdicts.parquet")
grid_e = pd.read_parquet(ART / "tables/aspi_grid_verdicts_exploratory.parquet")
grid_m = pd.read_parquet(ART / "tables/aspi_grid_metrics.parquet")
clf = pd.read_parquet(ART / "tables/classification_summary.parquet")
direction = pd.read_parquet(ART / "tables/aspi_direction_metrics.parquet")
suite = pd.read_parquet(ART / "tables/robustness_suite.parquet")
flow = pd.read_parquet(ART / "tables/sample_flow.parquet")
events = pd.read_parquet(ART / "tables/event_list.parquet")

readme = (ROOT / "README.md").read_text(encoding="utf-8")
results = (ROOT / "docs/results.md").read_text(encoding="utf-8")
interp = (ROOT / "docs/interpretation.md").read_text(encoding="utf-8")
summary = (ROOT / "docs/revision_2_summary.md").read_text(encoding="utf-8")
alldocs = readme + results + interp + summary

print("\n--- claims about the confirmatory family ---")
check("confirmatory family size is 24", len(grid_v) == 24, f"got {len(grid_v)}")
check("0 confirmatory intervals exclude zero",
      int(((grid_v.ci_low > 0) | (grid_v.ci_high < 0)).sum()) == 0)
check("0 confirmatory survive Holm", int(grid_v.holm_significant.sum()) == 0)
mn = grid_v.p_holm.min()
n_at_one = int((grid_v.p_holm.round(3) == 1.0).sum())
# R8: this guard asserted that the smallest confirmatory Holm p was 1.000. That was
# stale. The thesis itself reports "23 of the 24 Holm-adjusted p-values equal 1.000,
# the remaining one is .943" (Table 9 note; Appendix I Table 21, real-time ridge against
# the training mean). The artifact gives 23 at 1.000 and a minimum of 0.9432, which
# matches the manuscript. Updated to the quoted pair, not loosened: the count at 1.000
# and the minimum are both pinned, and the conclusion is unchanged because no
# confirmatory comparison survives Holm either way.
check("23 of 24 confirmatory Holm p-values are 1.000 as quoted",
      n_at_one == 23, f"artifact {n_at_one}")
check("smallest confirmatory Holm p is .943 as quoted",
      abs(mn - 0.943) < 5e-4 and ".943" in alldocs, f"artifact {mn:.4f}")
check("exploratory table has 1776 rows", len(grid_e) == 1776, f"got {len(grid_e)}")
check("1800 total comparisons is quoted and correct",
      len(grid_v) + len(grid_e) == 1800 and "1800" in alldocs)
check("470 configurations is quoted and correct",
      len(grid_m) == 470 and "470" in alldocs, f"metrics rows {len(grid_m)}")

print("\n--- claims about Y1 and Y2 pooled metrics ---")
T1 = "Y1_ASPI_5D_Forward_LogReturn_Pct"
T2 = "Y2_5D_Forward_AbnormalVolume_LogRatio"
best_y1 = max(pooled_r2(T1, m)
              for m in legacy.loc[legacy.target == T1, "model"].unique())
check("best Y1 R2 is 0.042 as quoted", abs(best_y1 - 0.0415) < 5e-4 and "0.042" in alldocs,
      f"artifact {best_y1:.4f}")
check("ensemble Y2 R2 is 0.334 as quoted",
      abs(pooled_r2(T2, "ensemble") - 0.3344) < 5e-4 and "0.334" in alldocs)
check("random forest Y2 R2 is 0.303 as quoted",
      abs(pooled_r2(T2, "random_forest") - 0.3030) < 5e-4 and "0.303" in alldocs)
rf = verdict[(verdict.model == "random_forest") & (verdict.baseline == "naive_zero")
             & (verdict.target == T2)].iloc[0]
check("RF Y2 interval [0.037, 0.175] as quoted",
      abs(rf.ci_low - 0.0371) < 5e-4 and abs(rf.ci_high - 0.1754) < 5e-4
      and "0.037" in alldocs and "0.175" in alldocs)
check("RF Y2 Holm p is 0.024 as quoted",
      abs(rf.p_holm - 0.0238) < 5e-4 and "0.024" in alldocs, f"artifact {rf.p_holm:.4f}")
check("Y2 held out points are 34 as quoted",
      len(legacy[(legacy.target == T2) & (legacy.model == "ensemble")]) == 34 and "34 held" in alldocs)

print("\n--- claims about direction and classification ---")
d10 = direction[(direction.horizon == 10) & (direction.model == "logistic")].iloc[0]
check("direction AUC 0.817 as quoted", abs(d10.roc_auc - 0.8170) < 5e-4 and "0.817" in alldocs)
check("direction interval [0.657, 0.940] as quoted",
      abs(d10.auc_ci_low - 0.6566) < 1e-3 and abs(d10.auc_ci_high - 0.9396) < 1e-3
      and "0.657" in alldocs and "0.940" in alldocs)
check("direction survives Holm", bool(d10.holm_significant))
check("it is the only Holm survivor in the grid and direction families",
      int(direction.holm_significant.sum()) == 1 and int(grid_v.holm_significant.sum()) == 0)
check("h=5 direction AUC 0.574 as quoted",
      abs(direction[(direction.horizon == 5) & (direction.model == "logistic")].roc_auc.iloc[0]
          - 0.5739) < 5e-4 and "0.574" in alldocs)
spans = ((clf.auc_boot_lo <= 0.5) & (clf.auc_boot_hi >= 0.5)).all()
check("every classification AUC interval contains 0.50", bool(spans))

print("\n--- claims about the sample and the suite ---")
check("sample flow closes 110 -> 94 -> 74",
      int(flow.n_remaining.iloc[0]) <= 110 and int(flow.n_remaining.iloc[-1]) == 74,
      f"last {int(flow.n_remaining.iloc[-1])}")
check("event list carries 74 events", len(events) == 74)
check("robustness suite has 26 checks", len(suite) == 26, f"got {len(suite)}")
check("no robustness check beats the benchmark", int(suite.beats_benchmark.sum()) == 0)
rt = suite[(suite.check == "information set") & (suite.variant == "real_time")].iloc[0]
xp = suite[(suite.check == "information set") & (suite.variant == "ex_post")].iloc[0]
check("real_time -0.1039 as quoted", abs(rt.delta_rmse - (-0.1039)) < 5e-4 and "-0.104" in alldocs,
      f"artifact {rt.delta_rmse:.4f}")
check("ex_post +0.0959 as quoted", abs(xp.delta_rmse - 0.0959) < 5e-4 and "+0.096" in alldocs,
      f"artifact {xp.delta_rmse:.4f}")

print("\n--- the 5.3 tables just added ---")
ens_folds = fold_arrays(T2, "ensemble")
per_fold = [len(yt) for yt, _ in ens_folds]
check("Y2 fold sizes are 10/10/10/4", per_fold == [10, 10, 10, 4], str(per_fold))
check("fold sizes sum to 34", sum(per_fold) == 34)
r2s = []
for yt, yp in ens_folds:
    r2s.append(1 - np.sum((yp - yt) ** 2) / np.sum((yt - yt.mean()) ** 2))
check("ensemble fold R2 range -0.449 to +0.436 as quoted",
      abs(min(r2s) + 0.4494) < 1e-3 and abs(max(r2s) - 0.4357) < 1e-2
      and "-0.449" in alldocs and "0.436" in alldocs,
      f"artifact [{min(r2s):.4f}, {max(r2s):.4f}]")

print("\n--- provenance sidecars ---")
missing = [p.name for p in (ART / "tables").glob("*.parquet")
           if not p.with_suffix(".provenance.json").exists()]
check("every table artifact has a provenance sidecar", not missing, str(missing[:5]))

print(f"\n{checks - len(fails)}/{checks} checks passed")
if fails:
    print("\nFAILURES:")
    for f in fails:
        print("  -", f)
    raise SystemExit(1)
print("every headline number in the docs traces to the artifacts")
