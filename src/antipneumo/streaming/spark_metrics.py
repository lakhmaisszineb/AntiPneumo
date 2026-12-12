def build_spark_job(bootstrap="localhost:9092", checkpoint="data/processed/spark_checkpoint", run_id=None):
    """Build a Spark 3.5.10 Kafka Structured Streaming metrics reader."""
    from pyspark.sql import SparkSession
    from pyspark.sql.functions import avg, col, from_json, from_unixtime
    from pyspark.sql.types import DoubleType, IntegerType, StringType, StructField, StructType

    connector = "org.apache.spark:spark-sql-kafka-0-10_2.12:3.5.10"
    spark = (SparkSession.builder.appName("AntiPneumo-Metrics")
             .master("local[2]")
             .config("spark.jars.packages", connector)
             .config("spark.sql.shuffle.partitions", "2")
             .getOrCreate())
    spark.sparkContext.setLogLevel("WARN")

    schema = StructType([
        StructField("client_id", StringType(), True),
        StructField("round_id", IntegerType(), True),
        StructField("epoch", IntegerType(), True),
        StructField("train_loss", DoubleType(), True),
        StructField("validation_loss", DoubleType(), True),
        StructField("validation_accuracy", DoubleType(), True),
        StructField("validation_precision", DoubleType(), True),
        StructField("validation_recall", DoubleType(), True),
        StructField("validation_f1", DoubleType(), True),
        StructField("timestamp", DoubleType(), True),
        StructField("run_id", StringType(), True),
    ])

    raw = (spark.readStream.format("kafka")
           .option("kafka.bootstrap.servers", bootstrap)
           .option("subscribe", "training-metrics")
           .option("startingOffsets", "latest")
           .option("failOnDataLoss", "false")
           .load())
    events = (raw.select(from_json(col("value").cast("string"), schema).alias("event"))
              .select("event.*")
              .filter(col("run_id").isNotNull() & col("client_id").isNotNull() & col("round_id").isNotNull()))
    if run_id:
        events = events.filter(col("run_id") == run_id)
    events = events.withColumn("event_timestamp", from_unixtime(col("timestamp")).cast("timestamp"))

    aggregates = (events.groupBy("round_id", "client_id")
                  .agg(avg("train_loss").alias("avg_train_loss"),
                       avg("validation_accuracy").alias("avg_validation_accuracy"),
                       avg("validation_f1").alias("avg_validation_f1")))
    writer = (aggregates.writeStream.format("console")
              .option("truncate", False)
              .option("checkpointLocation", checkpoint)
              .outputMode("complete"))
    return spark, writer
