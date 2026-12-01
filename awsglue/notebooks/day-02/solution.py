"""Day 02 — one pipeline, three APIs.

Pipeline: read transactions.csv, keep completed rows, total + count per
merchant_category, highest total first.

APIs:
  * use_dataframe   — spark.read.csv + Catalyst-visible expressions
  * use_rdd         — textFile + Python lambdas (opaque to Catalyst)
  * use_pydataset   — RDD[Row] + explicit StructType (closest Python form
                      of a Dataset; Catalyst resumes above an ExistingRDD leaf)

Extracted from day02.ipynb (cell 8). No SparkSession is created at import.
"""

import os

from pyspark.sql import Row, SparkSession
from pyspark.sql import functions as F
from pyspark.sql.types import DoubleType, StringType, StructField, StructType

HEADER = (
    "transaction_id,customer_id,amount,currency,transaction_type,"
    "status,merchant_category,timestamp,region"
)

DATA_FILE = "/opt/spark/apps/dataset/transactions.csv"

SCHEMA = StructType([
    StructField("transaction_id", StringType(), False),
    StructField("customer_id", StringType(), False),
    StructField("amount", DoubleType(), False),
    StructField("currency", StringType(), False),
    StructField("transaction_type", StringType(), False),
    StructField("status", StringType(), False),
    StructField("merchant_category", StringType(), False),
    StructField("timestamp", StringType(), False),
    StructField("region", StringType(), False),
])

# local[2] keeps driver and executors in the Jupyter container. Set
# SPARK_MASTER=spark://spark-master:7077 only after the worker images run
# the same Python minor version as the driver.
MASTER = os.environ.get("SPARK_MASTER", "local[2]")


def spark_session(app_name: str = "day02-xp") -> SparkSession:
    return (
        SparkSession.builder.appName(app_name)
        .master(MASTER)
        .config("spark.executor.memory", "2g")
        .getOrCreate()
    )


def use_dataframe(spark: SparkSession):
    df = spark.read.option("header", True).schema(SCHEMA).csv(DATA_FILE)
    return (
        df.filter(F.col("status") == "completed")
        .groupBy("merchant_category")
        .agg(
            F.sum("amount").alias("total_amount"),
            F.count("*").alias("txn_count"),
        )
        .orderBy(
            F.col("total_amount").desc(),
            F.col("merchant_category"),
        )
    )


def use_rdd(spark: SparkSession):
    lines = spark.sparkContext.textFile(DATA_FILE)
    data = lines.filter(lambda line: line != HEADER)

    def parse(line):
        f = line.split(",")
        if f[5] != "completed":  # the DataFrame paths filter this in the plan
            return None
        return f[6], (float(f[2]), 1)  # category -> (amount, count)

    return (
        data.map(parse)
        .filter(lambda kv: kv is not None)
        .reduceByKey(lambda a, b: (a[0] + b[0], a[1] + b[1]))
        .map(lambda kv: (kv[0], kv[1][0], kv[1][1]))
        .sortBy(lambda r: (-r[1], r[0]))
    )


def use_pydataset(spark: SparkSession):
    """Python has no Dataset[T]: build an RDD[Row] with an explicit schema.

    Catalyst optimises the aggregate and sort above the RDD, but the leaf
    is Scan ExistingRDD, so there is no file pushdown or column pruning.
    """

    def to_row(line):
        f = line.split(",")
        return Row(
            transaction_id=f[0], customer_id=f[1], amount=float(f[2]),
            currency=f[3], transaction_type=f[4], status=f[5],
            merchant_category=f[6], timestamp=f[7], region=f[8],
        )

    rdd = spark.sparkContext.textFile(DATA_FILE).filter(lambda line: line != HEADER)
    df = spark.createDataFrame(rdd.map(to_row), schema=SCHEMA)
    return (
        df.filter(df.status == "completed")
        .groupBy("merchant_category")
        .agg(
            F.sum("amount").alias("total_amount"),
            F.count("*").alias("txn_count"),
        )
        .orderBy(
            F.col("total_amount").desc(),
            F.col("merchant_category"),
        )
    )


def rdd_only(spark: SparkSession):
    """The two RDD-only behaviours from question 2."""
    rdd = spark.sparkContext.textFile(DATA_FILE).filter(lambda l: l != HEADER)
    pairs = rdd.map(lambda l: (l.split(",")[6], float(l.split(",")[2])))

    # 1) one setup/teardown per partition, arbitrary (non-tabular) state
    per_partition = pairs.mapPartitionsWithIndex(
        lambda idx, rows: [(idx, sum(amount for _, amount in rows))]
    ).collect()

    # 2) stable, contiguous global index: monotonically_increasing_id()
    #    is neither contiguous nor stable across recomputes.
    indexed = pairs.zipWithIndex().take(5)
    return sorted(per_partition), indexed


def show_plans(spark: SparkSession):
    for name, fn in (
        ("DataFrame", use_dataframe),
        ("RDD (textfile)", use_rdd),
        ("Dataset[Row] via createDataFrame", use_pydataset),
    ):
        print(f"\n=== {name} ===")
        result = fn(spark)
        if hasattr(result, "explain"):
            result.explain("formatted")
            result.show(truncate=False)
        else:
            for row in result.collect():
                print(row)
