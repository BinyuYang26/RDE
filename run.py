import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
import math
from pathlib import Path
import sys

from estimators import estimate_one_sided, estimate_two_sided
from simulation import simulate_dataset


METHODS = ("two_sided", "one_sided")
ESTIMATE_FIELDS = (
    "lambda_h", "mu_h", "replication", "method",
    "estimate_lambda_h", "estimate_mu_h",
)
SUMMARY_FIELDS = (
    "lambda_h", "mu_h", "capacity", "replications",
    "two_sided_mean", "two_sided_rmse", "two_sided_mape_pct", "two_sided_mae",
    "one_sided_mean", "one_sided_rmse", "one_sided_mape_pct", "one_sided_mae",
)


def positive_integer(value):
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("Must be a positive integer.")
    return number


def execute_replication(task):
    scenario_index, replication = task
    sample = simulate_dataset(scenario_index, replication, seed=42)
    observed_lambda = sample["stats"]["observed_lambda_s"]
    observed_mu = sample["stats"]["observed_mu_s"]
    estimates = (
        estimate_two_sided(sample["y_s"], observed_lambda, observed_mu),
        estimate_one_sided(sample["y_s"], observed_lambda),
    )
    rows = []
    for method, estimate in zip(METHODS, estimates):
        if not all(math.isfinite(estimate[key]) for key in ("estimate_lambda_h", "estimate_mu_h")):
            raise RuntimeError("Nonfinite estimate for scenario %d, replication %d, method %s."
                               % (scenario_index, replication, method))
        row = {
            "lambda_h": 100,
            "mu_h": 105 + 10 * scenario_index,
            "capacity": 20,
            "replication": replication,
            "method": method,
        }
        row.update(estimate)
        rows.append(row)
    return rows


def summarize(rows, replications):
    summary = []
    for mu in range(105, 196, 10):
        result = {"lambda_h": 100, "mu_h": mu, "capacity": 20, "replications": replications}
        for method in METHODS:
            group = [row for row in rows if row["mu_h"] == mu and row["method"] == method]
            if len(group) != replications or {row["replication"] for row in group} != set(range(replications)):
                raise RuntimeError("Incomplete results for mu=%d, method=%s." % (mu, method))
            estimates = [row["estimate_mu_h"] for row in group]
            errors = [estimate - mu for estimate in estimates]
            if not all(math.isfinite(value) for value in estimates):
                raise RuntimeError("Cannot summarize nonfinite estimates.")
            result[method + "_mean"] = math.fsum(estimates) / replications
            result[method + "_rmse"] = math.sqrt(math.fsum(value * value for value in errors) / replications)
            result[method + "_mape_pct"] = math.fsum(abs(value) * 100 / mu for value in errors) / replications
            result[method + "_mae"] = math.fsum(abs(value) for value in errors) / replications
        summary.append(result)
    return summary


def run_experiment(replications):
    output = Path(__file__).resolve().parent / "results"
    output.mkdir(parents=True, exist_ok=True)
    estimates_path = output / "estimates.csv"
    summary_path = output / "estimation_summary.csv"
    summary_path.unlink(missing_ok=True)
    tasks = [(scenario_index, replication)
             for scenario_index in range(10)
             for replication in range(replications)]
    rows = []
    with estimates_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=ESTIMATE_FIELDS)
        writer.writeheader()

        def collect(results):
            for completed, estimates in enumerate(results, start=1):
                writer.writerows({field: row[field] for field in ESTIMATE_FIELDS} for row in estimates)
                handle.flush()
                rows.extend(estimates)
                if completed % 100 == 0 or completed == len(tasks):
                    print("Completed %d/%d datasets." % (completed, len(tasks)), flush=True)

        with ProcessPoolExecutor(max_workers=4) as executor:
            collect(executor.map(execute_replication, tasks))
    summary = summarize(rows, replications)
    with summary_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=SUMMARY_FIELDS)
        writer.writeheader()
        writer.writerows(summary)
    print("Saved %s" % estimates_path)
    print("Saved %s" % summary_path)


def main():
    parser = argparse.ArgumentParser(description="Run the two-sided and one-sided demand estimation experiments.")
    parser.add_argument("--replications", type=positive_integer, default=200)
    args = parser.parse_args()
    try:
        run_experiment(args.replications)
    except Exception as error:
        print("Experiment failed: %s: %s" % (type(error).__name__, error), file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
