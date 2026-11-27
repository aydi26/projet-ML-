"""Every figure the written deliverables quote, printed from the record. Owner: Module 4.

    python scripts/report_numbers.py                         # validation figures
    python scripts/report_numbers.py --final-test <date>      # adds the test block

The week 3 and week 4 documents, `docs/10_LIMITATIONS_LOG.md` and
`docs/11_ALGORITHM_CARD_DL.md` quote the same numbers in four places. Typing them
four times is the obvious way to introduce a figure that no run supports, so this
script is the single source: it reads `experiments/results/`, prints the markdown
rows and the LaTeX macro bodies, and nothing in the documents is retyped from a
terminal that has since scrolled away.

It deliberately computes nothing that a run did not record. The one derived
quantity is lift over the block's own chance level, and it exists because raw
average precision is not comparable between blocks of different prevalence --
the trap that made LightGBM look like it improved out of time (train 0.2607,
validation 0.2629, but 1.968x against 1.738x in lift).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.config import RESULTS  # noqa: E402

VERSIONS = [("v0_1", "20261126"), ("v0_2", "20261126"), ("v0_3", "20261126"), ("v0_4", "20261127")]
MACRO = {  # version -> the week-4 macro that carries its test figure
    "baseline": "testBaseline", "v0_1": "testVone", "v0_2": "testVtwo",
    "v0_3": "testVthree", "v0_4": "testVfour",
    "lc_grade": "testGrade", "lc_int_rate": "testRate",
}
LATEX_NAME = {
    "baseline": "Baseline (week 2)",
    "v0_1": "v0.1 logistic regression",
    "v0_2": "v0.2 LightGBM",
    "v0_3": "v0.3 stacking",
    "v0_4": "v0.4 FT-Transformer",
    "lc_grade": "Lending Club \\texttt{grade}",
    "lc_int_rate": "Lending Club \\texttt{int\\_rate}",
}


def _week2() -> dict:
    return json.loads((RESULTS / "week2_baseline.json").read_text(encoding="utf-8"))


def winners(feature_set: str) -> pd.DataFrame:
    """One row per version: the model that carries it, on mean validation AP."""
    week2 = _week2()
    rows = [{
        "version": "baseline", "model": "logreg",
        "ap": week2["baseline_logreg"]["pr_auc"], "lo": week2["baseline_logreg"]["pr_auc_ci"][0],
        "hi": week2["baseline_logreg"]["pr_auc_ci"][1], "seeds": 1,
    }]
    for version, date in VERSIONS:
        path = RESULTS / f"{version}__summary-{feature_set}__{date}.csv"
        if not path.exists():
            print(f"  (no record yet for {version} on {feature_set}: {path.name})")
            continue
        summary = pd.read_csv(path)
        best = summary.loc[summary["valid_ap_mean"].idxmax()]
        rows.append({
            "version": version, "model": best["model"], "ap": best["valid_ap_mean"],
            "lo": best["valid_ap_min"], "hi": best["valid_ap_max"],
            "seeds": int(best.get("n_seeds", 0)) or None,
        })
    return pd.DataFrame(rows)


def seed_mean_differences(feature_set: str, date: str) -> dict[str, dict]:
    """v0.4's comparison against each reference, averaged over the seeds present.

    The per-seed paired difference and the difference of the three-seed means
    are two different statistics, and quoting one as the other is how a report
    ends up with a number no run supports. This returns the mean of the paired
    differences, and counts the seeds whose interval excludes zero in v0.4's
    favour, which is what the "seeds won" column means.
    """
    out: dict[str, dict] = {}
    runs = []
    for seed in (42, 43, 44):
        path = RESULTS / f"v0_4__ft_transformer-{feature_set}__seed{seed}__{date}.json"
        if path.exists():
            runs.append(json.loads(path.read_text(encoding="utf-8"))["compare"])
    for reference in {k for run in runs for k in run}:
        values = [run[reference]["difference"] for run in runs if reference in run]
        wins = sum(1 for run in runs if reference in run
                   and run[reference]["difference"] > 0 and run[reference]["excludes_zero"])
        out[reference] = {"mean": sum(values) / len(values), "per_seed": values,
                          "wins": wins, "n_seeds": len(values)}
    return out


def v0_4_detail(feature_set: str, date: str, seed: int = 42) -> dict | None:
    path = RESULTS / f"v0_4__ft_transformer-{feature_set}__seed{seed}__{date}.json"
    if not path.exists():
        print(f"  (no record yet: {path.name})")
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--feature-sets", nargs="+", default=["extended", "approved"])
    ap.add_argument("--v0-4-date", default="20261127")
    ap.add_argument("--final-test", default=None, help="date field of final_test__<date>.json")
    args = ap.parse_args()

    week2 = _week2()
    chance = week2["baseline_logreg"]["pr_auc_chance"]

    for feature_set in args.feature_sets:
        print(f"\n{'=' * 74}\n{feature_set} features — validation block (chance {chance:.4f})\n{'=' * 74}")
        table = winners(feature_set)
        table["lift"] = table["ap"] / chance
        print(table.round(4).to_string(index=False))

        run = v0_4_detail(feature_set, args.v0_4_date)
        if run is None:
            continue

        print(f"\n--- v0.4 seed 42, {feature_set} ---")
        valid = run["valid"]
        print(f"AP {valid['pr_auc']:.4f} [{run['valid_ci'][1]:.4f}, {run['valid_ci'][2]:.4f}]"
              f"   ROC-AUC {valid['roc_auc']:.4f}   Brier {valid['brier']:.4f}   ECE {valid['ece']:.4f}")
        print(f"train AP {run['train_metric']:.4f} (lift {run['train_metric'] / 0.1325:.3f}x on a 13.25% block)"
              f" vs valid lift {valid['pr_auc'] / chance:.3f}x — the prevalence correction")
        print(f"stopped at epoch {run['extra']['best_epoch']}, {run['seconds']:.0f}s, "
              f"best window AP {run['cv_mean']:.4f} over {run['n_folds']} window(s)")
        for reference, c in run["compare"].items():
            verdict = "differs" if c["excludes_zero"] else "NO detectable difference"
            print(f"  vs {reference:<12} {c['difference']:+.4f} [{c['lower']:+.4f}, {c['upper']:+.4f}]  {verdict}")

        row = table.set_index("version")
        if feature_set == "extended" and "v0_4" in row.index:
            # These must stay in step with the \newcommand block at the top of
            # report/latex/week3_models.tex, and with the COLUMN each one sits
            # in: \vfourVsTwo once occupied the "vs baseline" cell, which would
            # have printed the model as worse than the baseline it beats 3/3.
            print("\n--- week-3 LaTeX macros ---")
            print(f"\\newcommand{{\\vfourAP}}{{{row.loc['v0_4', 'ap']:.4f}}}")
            print(f"\\newcommand{{\\vfourLo}}{{{row.loc['v0_4', 'lo']:.4f}}}")
            print(f"\\newcommand{{\\vfourHi}}{{{row.loc['v0_4', 'hi']:.4f}}}")
            means = seed_mean_differences(feature_set, args.v0_4_date)
            for macro, reference in (("vfourVsBase", "baseline"), ("vfourVsGrade", "grade"),
                                     ("vfourVsTwo", "v0_2")):
                if reference in means:
                    value = means[reference]["mean"]
                    print(f"\\newcommand{{\\{macro}}}{{${'+' if value >= 0 else '-'}$"
                          f"{abs(value):.4f}}}")
            if "grade" in means:  # the "seeds won" column is read against grade
                print(f"\\newcommand{{\\vfourWins}}{{{means['grade']['wins']}/3}}")

    if args.final_test:
        # Accept a rehearsal too (`final_valid__<date>.json`), so the same
        # tooling can inspect the dry run that precedes the single scoring.
        candidates = [RESULTS / f"final_test__{args.final_test}.json",
                      RESULTS / f"final_valid__{args.final_test}.json"]
        path = next((p for p in candidates if p.exists()), None)
        if path is None:
            print(f"\n(no record yet: {' or '.join(p.name for p in candidates)})")
            return 0
        print(f"\n[reading {path.name}]")
        test = json.loads(path.read_text(encoding="utf-8"))
        # Labelled from the record, not hardcoded: a rehearsal printed under a
        # "TEST block" heading is how a validation number ends up quoted as the
        # final result.
        scored_block = str(test.get("block", "?")).upper()
        print(f"\n{'=' * 74}\n{scored_block} block — {test['n_rows']:,} rows, "
              f"{test['prevalence']:.4f} positive\n{'=' * 74}")
        for feature_set, block in test["feature_sets"].items():
            print(f"\n--- {feature_set} ---")
            rate = block["models"].get("lc_int_rate", {}).get("pr_auc")
            for name, m in block["models"].items():
                lift = m["pr_auc"] / m["pr_auc_chance"]
                against = f"{m['pr_auc'] - rate:+.4f}" if rate and name != "lc_int_rate" else "—"
                print(f"  {name:<14} {m['pr_auc']:.4f}  lift {lift:.3f}x  vs int_rate {against}")
            if feature_set == "extended":
                print("\n--- week-4 LaTeX macros ---")
                for name, m in block["models"].items():
                    if name in MACRO:
                        print(f"\\newcommand{{\\{MACRO[name]}}}{{{m['pr_auc']:.4f}}}")
                best = max((n for n in block["models"] if n.startswith(("v0_", "baseline"))),
                           key=lambda n: block["models"][n]["pr_auc"])
                print(f"\\newcommand{{\\testWinner}}{{{LATEX_NAME.get(best, best)}}}")
                if rate:
                    print(f"\\newcommand{{\\testWinnerVsRate}}{{${block['models'][best]['pr_auc'] - rate:+.4f}$}}")

                # The table body, generated rather than typed: twenty cells of
                # hand transcription is where a wrong number gets into a report.
                print("\n--- week-4 table body (paste between \\midrule and \\bottomrule) ---")
                chance = block["models"][best]["pr_auc_chance"]
                print(f"Chance (block prevalence) & {chance:.4f} & --- & 1.000$\\times$ \\\\")
                for name in ("baseline", "v0_1", "v0_2", "v0_3", "v0_4", "lc_grade", "lc_int_rate"):
                    m = block["models"].get(name)
                    if m is None:
                        continue
                    if name == "lc_grade":
                        print("\\midrule")
                    against = "---" if name == "lc_int_rate" or not rate \
                        else f"${m['pr_auc'] - rate:+.4f}$"
                    print(f"{LATEX_NAME.get(name, name)} & {m['pr_auc']:.4f} & {against} & "
                          f"{m['pr_auc'] / m['pr_auc_chance']:.3f}$\\times$ \\\\")

                print(f"\n--- paired differences on the {scored_block.lower()} block ---")
                for pair, c in block.get("pairs", {}).items():
                    verdict = "differs" if c["excludes_zero"] else "NO detectable difference"
                    print(f"  {pair:<24} {c['difference']:+.4f} "
                          f"[{c['lower']:+.4f}, {c['upper']:+.4f}]  {verdict}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
