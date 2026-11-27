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
            print("\n--- week-3 LaTeX macros ---")
            print(f"\\newcommand{{\\vfourAP}}{{{row.loc['v0_4', 'ap']:.4f}}}")
            print(f"\\newcommand{{\\vfourLo}}{{{row.loc['v0_4', 'lo']:.4f}}}")
            print(f"\\newcommand{{\\vfourHi}}{{{row.loc['v0_4', 'hi']:.4f}}}")
            vs_two = run["compare"].get("v0_2")
            if vs_two:
                print(f"\\newcommand{{\\vfourVsTwo}}{{${vs_two['difference']:+.4f}$ "
                      f"[${vs_two['lower']:+.4f}$, ${vs_two['upper']:+.4f}$]}}")
                print(f"\\newcommand{{\\vfourWins}}{{{'yes' if vs_two['difference'] > 0 else 'no'}}}")

    if args.final_test:
        path = RESULTS / f"final_test__{args.final_test}.json"
        if not path.exists():
            print(f"\n(no test record yet: {path.name})")
            return 0
        test = json.loads(path.read_text(encoding="utf-8"))
        print(f"\n{'=' * 74}\nTEST block — {test['n_rows']:,} rows, {test['prevalence']:.4f} positive\n{'=' * 74}")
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
                print(f"\\newcommand{{\\testWinner}}{{{best}}}")
                if rate:
                    print(f"\\newcommand{{\\testWinnerVsRate}}{{{block['models'][best]['pr_auc'] - rate:+.4f}}}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
