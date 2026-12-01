"""Day 02 harness — imports the real solution and checks it against an oracle.

Run from the workspace:
  docker compose exec \
    -e PYTHONPATH=/usr/local/spark/python:/usr/local/spark/python/lib/py4j-0.10.9.7-src.zip \
    jupyter python /home/jovyan/day-02/test.py

Covers:
  (a) base fixture        — all three APIs vs a stdlib CSV oracle
  (b) randomised inputs   — 5 seeds x 500 rows
  (c) scaling             — 1e3, 1e4, 1e5, 1e6 rows, correctness + timing
  (d) explicit edges      — header only, all filtered, one category,
                            zero amounts, tied totals
  plus the lazy-evaluation and RDD-only behaviours from the notebook.
"""

import csv
import os
import random
import shutil
import sys
import tempfile
import time
from collections import defaultdict

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import solution  # noqa: E402

from pyspark.sql import SparkSession  # noqa: E402

HEADER = getattr(
    solution,
    "HEADER",
    "transaction_id,customer_id,amount,currency,transaction_type,"
    "status,merchant_category,timestamp,region",
)
COLS = HEADER.split(",")
DATA_ATTR = "DATA" if hasattr(solution, "DATA") else "DATA_FILE"

FNS = {}
for api, names in {
    "dataframe": ("pipeline_dataframe", "use_dataframe"),
    "rdd": ("pipeline_rdd", "use_rdd"),
    "dataset_py": ("pipeline_dataset_py", "use_pydataset"),
}.items():
    for name in names:
        if hasattr(solution, name):
            FNS[api] = getattr(solution, name)
            break
    if api not in FNS:
        raise SystemExit(f"solution.py defines none of: {names}")

RESULTS = []


def check(name, ok, detail=""):
    RESULTS.append((name, ok, detail))
    print(("PASS" if ok else "FAIL"), name, "" if ok else detail)


def set_data(path):
    setattr(solution, DATA_ATTR, path)


def norm(result):
    """Normalise a DataFrame, an RDD, or a list to [(category, total, count)]."""
    rows = result.collect() if hasattr(result, "collect") else list(result)
    return [(str(r[0]), float(r[1]), int(r[2])) for r in rows]


def oracle(path):
    """Brute-force reference: stdlib CSV, no Spark."""
    totals = defaultdict(lambda: [0.0, 0])
    with open(path, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if row["status"] != "completed":
                continue
            t = totals[row["merchant_category"]]
            t[0] += float(row["amount"])
            t[1] += 1
    return sorted(
        ((k, v[0], v[1]) for k, v in totals.items()),
        key=lambda r: (-r[1], r[0]),
    )


def same(got, want, tol=1e-6):
    if len(got) != len(want):
        return False, f"len {len(got)} != {len(want)}"
    for g, w in zip(got, want):
        if g[0] != w[0]:
            return False, f"category {g[0]!r} != {w[0]!r}"
        if g[2] != w[2]:
            return False, f"{g[0]} count {g[2]} != {w[2]}"
        if abs(g[1] - w[1]) > tol * max(1.0, abs(w[1])):
            return False, f"{g[0]} total {g[1]} != {w[1]}"
    return True, ""


def write_rows(path, rows):
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(COLS)
        w.writerows(rows)


def write_generated(path, n, seed=0, cats=None, statuses=None):
    rnd = random.Random(seed)
    cats = cats or ["retail", "banking", "food", "travel", "electronics", "investment"]
    statuses = statuses or ["completed"] * 6 + ["failed", "pending"]
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(COLS)
        for i in range(n):
            w.writerow([
                f"TXN{i:09d}", f"CUST{rnd.randrange(5000):05d}",
                f"{rnd.uniform(0, 5000):.2f}", "USD", "purchase",
                rnd.choice(statuses), rnd.choice(cats),
                "2024-01-15 10:30:00", "NA",
            ])


def check_all_apis(spark, label, path):
    set_data(path)
    want = oracle(path)
    for api, fn in FNS.items():
        ok, why = same(norm(fn(spark)), want)
        check(f"{label}/{api}", ok, why)


def run_suite(spark, tmp):
    # (a) base fixture
    base = os.path.join(tmp, "base.csv")
    write_generated(base, 200, seed=1)
    check_all_apis(spark, "base", base)

    # (d) explicit edge cases
    edges = {
        "header_only": [],
        "all_failed": [
            [f"T{i}", f"C{i}", "10.00", "USD", "purchase", "failed", "retail",
             "2024-01-15 10:30:00", "NA"] for i in range(50)
        ],
        "one_category": [
            [f"T{i}", f"C{i}", f"{i}.50", "USD", "purchase", "completed", "retail",
             "2024-01-15 10:30:00", "NA"] for i in range(50)
        ],
        "zero_amounts": [
            [f"T{i}", f"C{i}", "0.00", "USD", "purchase", "completed", "retail",
             "2024-01-15 10:30:00", "NA"] for i in range(50)
        ],
        "tie_totals": [
            ["T1", "C1", "100.00", "USD", "purchase", "completed", "b",
             "2024-01-15 10:30:00", "NA"],
            ["T2", "C2", "100.00", "USD", "purchase", "completed", "a",
             "2024-01-15 10:30:00", "NA"],
        ],
    }
    for name, rows in edges.items():
        p = os.path.join(tmp, f"edge_{name}.csv")
        write_rows(p, rows)
        check_all_apis(spark, f"edge/{name}", p)

    # (b) randomised medium inputs
    for seed in range(1, 6):
        p = os.path.join(tmp, f"rand_{seed}.csv")
        write_generated(p, 500, seed=seed)
        check_all_apis(spark, f"random/seed{seed}", p)

    # RDD-only demonstrations from the notebook
    sc = spark.sparkContext
    set_data(base)
    pairs = (
        sc.textFile(base)
        .filter(lambda line: line != HEADER)
        .map(lambda line: (line.split(",")[6], float(line.split(",")[2])))
    )
    per_part = pairs.mapPartitionsWithIndex(
        lambda idx, rows: [(idx, sum(amount for _, amount in rows))]
    ).collect()
    total = sum(s for _, s in per_part)
    expected_total = sum(a for _, a in pairs.collect())
    check("rdd/mapPartitionsWithIndex_total",
          abs(total - expected_total) < 1e-6,
          f"{total} != {expected_total}")

    indexes = pairs.zipWithIndex().map(lambda pair: pair[1]).collect()
    check("rdd/zipWithIndex_contiguous",
          indexes == list(range(len(indexes))),
          f"{indexes[:5]}...")

    # lazy evaluation: transformations return fast, the action triggers work
    t0 = time.perf_counter()
    plan = FNS["dataframe"](spark)
    build = time.perf_counter() - t0
    check("lazy/plan_build_is_fast", build < 1.0, f"{build:.3f}s")
    t0 = time.perf_counter()
    plan.collect()
    action = time.perf_counter() - t0
    print(f"     plan build {build * 1000:.1f} ms, action {action * 1000:.1f} ms")

    # (c) scaling, with correctness at every size
    print("\nsize       dataframe_s  rdd_s     dataset_py_s")
    for n in (1_000, 10_000, 100_000, 1_000_000):
        p = os.path.join(tmp, f"scale_{n}.csv")
        write_generated(p, n, seed=7)
        set_data(p)
        want = oracle(p)
        apis = ["dataframe", "rdd"] if n >= 1_000_000 else list(FNS)
        times = {}
        for api in apis:
            t0 = time.perf_counter()
            got = norm(FNS[api](spark))
            times[api] = time.perf_counter() - t0
            ok, why = same(got, want)
            check(f"scale/{n}/{api}", ok, why)
        def fmt(value):
            return f"{value:.2f}" if value is not None else "-"

        print(
            f"{n:<10} {fmt(times.get('dataframe')):<12} "
            f"{fmt(times.get('rdd')):<9} {fmt(times.get('dataset_py'))}"
        )
        os.remove(p)


def main():
    spark = (
        SparkSession.builder.appName("day02-harness")
        .master("local[2]")
        .config("spark.sql.shuffle.partitions", "4")
        .getOrCreate()
    )
    tmp = tempfile.mkdtemp(prefix="day02_")
    try:
        run_suite(spark, tmp)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
        spark.stop()

    failed = [r for r in RESULTS if not r[1]]
    print(f"\n{len(RESULTS) - len(failed)}/{len(RESULTS)} checks passed")
    if failed:
        print("FAILED:", ", ".join(name for name, _, _ in failed))
        sys.exit(1)
    print("ALL PASS")


if __name__ == "__main__":
    main()
