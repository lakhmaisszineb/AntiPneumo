def build_spark_job(bootstrap="localhost:9092", checkpoint="data/processed/spark_checkpoint"):
    """Build a Spark Structured Streaming Kafka metrics reader. Requires pyspark."""
    from pyspark.sql import SparkSession
    from pyspark.sql.functions import from_json, col, window, avg
    from pyspark.sql.types import StructType, StructField, StringType, IntegerType, DoubleType, TimestampType
    spark = SparkSession.builder.appName("AntiPneumo-Metrics").master("local[2]").getOrCreate()
    schema = StructType([
        StructField("client_id", StringType()), StructField("round_id", IntegerType()),
        StructField("epoch", IntegerType()), StructField("train_loss", DoubleType()),
        StructField("validation_accuracy", DoubleType()), StructField("timestamp", TimestampType()),
    ])
    raw = spark.readStream.format("kafka").option("kafka.bootstrap.servers", bootstrap).option("subscribe", "training-metrics").option("startingOffsets", "latest").load()
    events = raw.select(from_json(col("value").cast("string"), schema).alias("event")).select("event.*")
    aggregates = events.groupBy("round_id", "client_id").agg(avg("train_loss").alias("avg_train_loss"), avg("validation_accuracy").alias("avg_validation_accuracy"))
    return spark, aggregates.writeStream.format("console").option("truncate", False).option("checkpointLocation", checkpoint).outputMode("complete")
