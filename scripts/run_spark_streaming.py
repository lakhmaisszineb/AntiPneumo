from antipneumo.streaming.spark_metrics import build_spark_job

if __name__ == "__main__":
    _, writer = build_spark_job()
    writer.start().awaitTermination()
