from pyspark import pipelines as dp
from pyspark.sql import functions as F

# --------------------------------------------------
# 1. SOURCE TABLES
# --------------------------------------------------
silver_events_table = "main.silver.order_events"
silver_orders_table = "main.silver.orders"

# --------------------------------------------------
# 2. GOLD MATERIALIZED VIEW
# --------------------------------------------------
@dp.materialized_view(
    name="order_processing_times",
    comment="Gold analytics - order processing time between all chronological status pairs",
    refresh_policy="incremental"
)
def order_processing_times():
    # --------------------------------------------------
    # 3. READ SILVER TABLES
    # --------------------------------------------------
    events_df = spark.read.table(silver_events_table)
    orders_df = spark.read.table(silver_orders_table)

    # --------------------------------------------------
    # 4. GET TIMESTAMP FOR EACH ORDER STATUS
    # --------------------------------------------------
    status_times_df = (
        events_df
        .groupBy("order_id", "status")
        .agg(
            F.min("event_timestamp").alias("status_timestamp")
        )
    )

    # --------------------------------------------------
    # 5. CREATE START AND END STATUS DATAFRAMES
    # --------------------------------------------------
    start_df = status_times_df.select(
        F.col("order_id"),
        F.col("status").alias("start_status"),
        F.col("status_timestamp").alias("start_timestamp")
    )

    end_df = status_times_df.select(
        F.col("order_id"),
        F.col("status").alias("end_status"),
        F.col("status_timestamp").alias("end_timestamp")
    )

    # --------------------------------------------------
    # 6. CREATE ALL CHRONOLOGICAL STATUS PAIRS
    # --------------------------------------------------
    status_pairs_df = (
        start_df.alias("start")
        .join(
            end_df.alias("end"),
            (
                (F.col("start.order_id") == F.col("end.order_id"))
                &
                (F.col("end.end_timestamp") > F.col("start.start_timestamp"))
            ),
            "inner"
        )
        .select(
            F.col("start.order_id").alias("order_id"),
            F.col("start.start_status").alias("start_status"),
            F.col("end.end_status").alias("end_status"),
            F.col("start.start_timestamp").alias("start_timestamp"),
            F.col("end.end_timestamp").alias("end_timestamp")
        )
    )

    # --------------------------------------------------
    # 7. CALCULATE PROCESSING TIME
    # --------------------------------------------------
    gold_df = (
        status_pairs_df
        .withColumn(
            "processing_seconds",
            (F.unix_timestamp("end_timestamp") - F.unix_timestamp("start_timestamp")).cast("long")
        )
        .withColumn(
            "processing_hours",
            F.round(F.col("processing_seconds") / 3600.0, 6)
        )
        .withColumn(
            "processing_days",
            F.round(F.col("processing_seconds") / 86400.0, 8)
        )
    )

    # --------------------------------------------------
    # 8. JOIN ORDER DETAILS
    # --------------------------------------------------
    order_details_df = orders_df.select(
        "order_id",
        "customer_id",
        "order_date",
        "amount"
    )

    gold_df = (
        gold_df
        .join(
            order_details_df,
            on="order_id",
            how="left"
        )
    )

    # --------------------------------------------------
    # 9. RETURN GOLD DATAFRAME
    # --------------------------------------------------
    return gold_df