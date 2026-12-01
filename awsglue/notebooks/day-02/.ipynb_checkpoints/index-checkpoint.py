"""Module Day 2
"""

df = spark.read.csv("/opt/spark/apps/dataset/transactions.csv", header=True, inferSchema=True)

df.printSchema()