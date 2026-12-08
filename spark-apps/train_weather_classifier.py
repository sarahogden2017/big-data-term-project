import argparse
import csv
import os
import time

from pyspark.ml import Pipeline
from pyspark.ml import PipelineModel
from pyspark.ml.classification import LogisticRegression
from pyspark.ml.evaluation import MulticlassClassificationEvaluator
from pyspark.ml.feature import Imputer, OneHotEncoder, StringIndexer, VectorAssembler
from pyspark.sql import SparkSession
from pyspark.sql.functions import (
    avg,
    col,
    lit,
    lower,
    percentile_approx,
    pow,
    sqrt,
    sum as spark_sum,
    to_timestamp,
    udf,
    unix_timestamp,
    when,
)
from pyspark.sql.types import DoubleType


OPENMETEO_PATH = "hdfs://namenode:9000/user/spark/openmeteo_stream_filetime"
OPENWEATHER_PATH = "hdfs://namenode:9000/user/spark/openweather_stream_filetime"
MODEL_PATH = "hdfs://namenode:9000/user/spark/openmeteo_openweather_model"
RESULTS_PATH = "hdfs://namenode:9000/user/spark/weather_classifier_results"
EVALUATION_OUTPUT_DIR = "/data/model-evaluation"
SOURCES = ("openmeteo", "openweather")
NUM_CV_FOLDS = 3
TEMPERATURE_RANGE_C = (-90.0, 60.0)
WIND_SPEED_RANGE_MPS = (0.0, 120.0)
HUMIDITY_RANGE_PCT = (0.0, 100.0)


def _temperature_c(value_column, unit_column):
    value = col(value_column).cast("double")
    unit = lower(col(unit_column))
    return (
        when(unit.contains("f"), (value - 32.0) * (5.0 / 9.0))
        .when(unit.contains("c"), value)
        .otherwise(lit(None).cast("double"))
    )


def _wind_speed_mps(value, unit):
    unit = lower(unit)
    return (
        when(
            unit.contains("mph")
            | unit.contains("mp/h")
            | unit.contains("mi"),
            value * 0.44704,
        )
        .when(unit.contains("km"), value / 3.6)
        .when(unit.contains("m/s") | unit.contains("m_s"), value)
        .otherwise(lit(None).cast("double"))
    )


def _prepare_openmeteo(spark):
    records = spark.read.parquet(OPENMETEO_PATH).filter(
        col("precipitation").isNotNull()
    )
    return (
        records.withColumn("source", lit("openmeteo"))
        .withColumn("event_time", to_timestamp("timestamp"))
        .withColumn(
            "temperature_c",
            _temperature_c("temperature_2m", "temperature_2m_unit"),
        )
        .withColumn(
            "wind_speed_mps",
            _wind_speed_mps(
                col("wind_speed_10m").cast("double"),
                col("wind_speed_10m_unit"),
            ),
        )
        .withColumn(
            "humidity_pct",
            col("relative_humidity_2m").cast("double"),
        )
        .withColumn(
            "label",
            when(col("precipitation") > 0.0, 1.0).otherwise(0.0),
        )
        .select(
            "source",
            "event_time",
            "temperature_c",
            "wind_speed_mps",
            "humidity_pct",
            "label",
        )
    )


def _prepare_openweather(spark):
    records = spark.read.parquet(OPENWEATHER_PATH).filter(
        col("weather_id").isNotNull()
    )
    precipitation_code = (
        col("weather_id").between(200, 299)
        | col("weather_id").between(300, 399)
        | col("weather_id").between(500, 599)
        | col("weather_id").between(600, 699)
    )

    return (
        records.withColumn("source", lit("openweather"))
        .withColumn("event_time", to_timestamp("timestamp"))
        .withColumn(
            "temperature_c",
            (col("temperature").cast("double") - 32.0) * (5.0 / 9.0),
        )
        .withColumn(
            "wind_speed_mps",
            col("wind_speed").cast("double") * 0.44704,
        )
        .withColumn("humidity_pct", col("humidity").cast("double"))
        .withColumn(
            "label",
            when(precipitation_code, 1.0).otherwise(0.0),
        )
        .select(
            "source",
            "event_time",
            "temperature_c",
            "wind_speed_mps",
            "humidity_pct",
            "label",
        )
    )


def _build_pipeline():
    return Pipeline(
        stages=[
            Imputer(
                inputCols=["humidity_pct"],
                outputCols=["humidity_filled"],
                strategy="mean",
            ),
            StringIndexer(
                inputCol="source",
                outputCol="source_index",
                handleInvalid="keep",
            ),
            OneHotEncoder(
                inputCols=["source_index"],
                outputCols=["source_vector"],
                handleInvalid="keep",
            ),
            VectorAssembler(
                inputCols=[
                    "temperature_c",
                    "wind_speed_mps",
                    "humidity_filled",
                    "source_vector",
                ],
                outputCol="features",
            ),
            LogisticRegression(
                featuresCol="features",
                labelCol="label",
                maxIter=50,
            ),
        ]
    )


def _evaluate(model, data):
    predictions = model.transform(data)
    accuracy = MulticlassClassificationEvaluator(
        labelCol="label",
        predictionCol="prediction",
        metricName="accuracy",
    ).evaluate(predictions)
    weighted_f1 = MulticlassClassificationEvaluator(
        labelCol="label",
        predictionCol="prediction",
        metricName="f1",
    ).evaluate(predictions)
    return predictions, float(accuracy), float(weighted_f1)


def _test_metrics(predictions):
    label = col("label")
    prediction = col("prediction")
    positive_probability = udf(
        lambda vector: float(vector[1]),
        DoubleType(),
    )
    scored_predictions = predictions.withColumn(
        "positive_probability",
        positive_probability(col("probability")),
    ).cache()
    probability = col("positive_probability")
    summary = scored_predictions.agg(
        spark_sum(
            when((label == 1.0) & (prediction == 1.0), 1).otherwise(0)
        ).alias("tp"),
        spark_sum(
            when((label == 0.0) & (prediction == 0.0), 1).otherwise(0)
        ).alias("tn"),
        spark_sum(
            when((label == 0.0) & (prediction == 1.0), 1).otherwise(0)
        ).alias("fp"),
        spark_sum(
            when((label == 1.0) & (prediction == 0.0), 1).otherwise(0)
        ).alias("fn"),
        sqrt(avg(pow(probability - label, 2))).alias("probability_rmse"),
    ).first()
    confusion = {
        "true_positive": int(summary["tp"] or 0),
        "true_negative": int(summary["tn"] or 0),
        "false_positive": int(summary["fp"] or 0),
        "false_negative": int(summary["fn"] or 0),
    }
    tp = confusion["true_positive"]
    tn = confusion["true_negative"]
    fp = confusion["false_positive"]
    fn = confusion["false_negative"]
    total = tp + tn + fp + fn
    precision = tp / float(tp + fp) if tp + fp else 0.0
    recall = tp / float(tp + fn) if tp + fn else 0.0
    metrics = {
        "accuracy": (tp + tn) / float(total) if total else 0.0,
        "precision": precision,
        "recall": recall,
        "f1": (
            2.0 * precision * recall / (precision + recall)
            if precision + recall
            else 0.0
        ),
        "probability_rmse": float(summary["probability_rmse"] or 0.0),
    }

    thresholds = [index / 100.0 for index in range(101)]
    roc_expressions = []
    for index, threshold in enumerate(thresholds):
        predicted_positive = probability >= lit(threshold)
        roc_expressions.extend(
            [
                spark_sum(
                    when(predicted_positive & (label == 1.0), 1).otherwise(0)
                ).alias("tp_{}".format(index)),
                spark_sum(
                    when(predicted_positive & (label == 0.0), 1).otherwise(0)
                ).alias("fp_{}".format(index)),
            ]
        )
    roc_counts = scored_predictions.agg(*roc_expressions).first()
    positive_count = tp + fn
    negative_count = tn + fp
    if not positive_count or not negative_count:
        raise ValueError("The test set must contain both classes to plot an ROC curve")
    roc_points = [(0.0, 0.0)]
    for index in reversed(range(len(thresholds))):
        true_positive_rate = (
            roc_counts["tp_{}".format(index)] / float(positive_count)
            if positive_count
            else 0.0
        )
        false_positive_rate = (
            roc_counts["fp_{}".format(index)] / float(negative_count)
            if negative_count
            else 0.0
        )
        roc_points.append((false_positive_rate, true_positive_rate))
    roc_points.append((1.0, 1.0))
    roc_points = sorted(set(roc_points))
    auc = sum(
        (right[0] - left[0]) * (right[1] + left[1]) / 2.0
        for left, right in zip(roc_points, roc_points[1:])
    )
    metrics["roc_auc"] = auc
    scored_predictions.unpersist()
    return metrics, confusion, roc_points


def _write_evaluation_outputs(metrics, confusion, roc_points):
    os.makedirs(EVALUATION_OUTPUT_DIR, exist_ok=True)
    with open(
        os.path.join(EVALUATION_OUTPUT_DIR, "test_metrics.csv"),
        "w",
        newline="",
    ) as metrics_file:
        writer = csv.writer(metrics_file)
        writer.writerow(["metric", "value"])
        writer.writerows(sorted(metrics.items()))

    with open(
        os.path.join(EVALUATION_OUTPUT_DIR, "confusion_matrix.csv"),
        "w",
        newline="",
    ) as matrix_file:
        writer = csv.writer(matrix_file)
        writer.writerow(["actual/predicted", "no (0)", "yes (1)"])
        writer.writerow(
            ["no (0)", confusion["true_negative"], confusion["false_positive"]]
        )
        writer.writerow(
            ["yes (1)", confusion["false_negative"], confusion["true_positive"]]
        )

    tn = confusion["true_negative"]
    fp = confusion["false_positive"]
    fn = confusion["false_negative"]
    tp = confusion["true_positive"]
    max_count = max(tn, fp, fn, tp, 1)
    cells = []
    for row_index, row in enumerate(((tn, fp), (fn, tp))):
        for column_index, count in enumerate(row):
            intensity = int(235 - 150 * count / float(max_count))
            x = 170 + column_index * 150
            y = 110 + row_index * 100
            cells.append(
                '<rect x="{}" y="{}" width="145" height="95" fill="rgb({},{},{})"/>'.format(
                    x, y, intensity, intensity, intensity
                )
            )
            cells.append(
                '<text x="{}" y="{}" text-anchor="middle" font-size="24">{}</text>'.format(
                    x + 72, y + 55, count
                )
            )
    confusion_svg = (
        '<svg xmlns="http://www.w3.org/2000/svg" width="640" height="390">'
        '<text x="320" y="32" text-anchor="middle" font-size="22">Test Confusion Matrix</text>'
        '<text x="320" y="70" text-anchor="middle" font-size="15">Predicted</text>'
        '<text x="242" y="100" text-anchor="middle">No (0)</text>'
        '<text x="392" y="100" text-anchor="middle">Yes (1)</text>'
        '<text x="145" y="165" text-anchor="end">Actual No (0)</text>'
        '<text x="145" y="265" text-anchor="end">Actual Yes (1)</text>'
        + "".join(cells)
        + "</svg>"
    )
    with open(
        os.path.join(EVALUATION_OUTPUT_DIR, "confusion_matrix.svg"),
        "w",
        encoding="utf-8",
    ) as svg_file:
        svg_file.write(confusion_svg)

    plot_left, plot_top = 70, 50
    plot_width, plot_height = 520, 330
    grid = []
    for tick in range(6):
        fraction = tick / 5.0
        x = plot_left + fraction * plot_width
        y = plot_top + (1.0 - fraction) * plot_height
        grid.append(
            '<line x1="{}" y1="{}" x2="{}" y2="{}" stroke="#ddd"/>'.format(
                x, plot_top, x, plot_top + plot_height
            )
        )
        grid.append(
            '<line x1="{}" y1="{}" x2="{}" y2="{}" stroke="#ddd"/>'.format(
                plot_left, y, plot_left + plot_width, y
            )
        )
        grid.append(
            '<text x="{}" y="{}" text-anchor="middle" font-size="12">{:.1f}</text>'.format(
                x, plot_top + plot_height + 22, fraction
            )
        )
        grid.append(
            '<text x="{}" y="{}" text-anchor="end" font-size="12">{:.1f}</text>'.format(
                plot_left - 10, y + 4, fraction
            )
        )
    roc_polyline = " ".join(
        "{:.1f},{:.1f}".format(
            plot_left + false_positive_rate * plot_width,
            plot_top + (1.0 - true_positive_rate) * plot_height,
        )
        for false_positive_rate, true_positive_rate in roc_points
    )
    roc_svg = (
        '<svg xmlns="http://www.w3.org/2000/svg" width="640" height="460">'
        '<text x="320" y="28" text-anchor="middle" font-size="22">Test ROC Curve (AUC = {:.3f})</text>'
        .format(metrics["roc_auc"])
        + "".join(grid)
        + '<line x1="{}" y1="{}" x2="{}" y2="{}" stroke="#888" stroke-dasharray="6,5"/>'.format(
            plot_left,
            plot_top + plot_height,
            plot_left + plot_width,
            plot_top,
        )
        + '<polyline points="{}" fill="none" stroke="#1769aa" stroke-width="3"/>'.format(
            roc_polyline
        )
        + '<text x="330" y="430" text-anchor="middle">False Positive Rate</text>'
        + '<text x="18" y="215" text-anchor="middle" transform="rotate(-90 18 215)">True Positive Rate</text>'
        + "</svg>"
    )
    with open(
        os.path.join(EVALUATION_OUTPUT_DIR, "roc_curve.svg"),
        "w",
        encoding="utf-8",
    ) as svg_file:
        svg_file.write(roc_svg)


def _cross_validate(train):
    boundaries = train.groupBy("source").agg(
        percentile_approx("event_epoch", 0.5, 10000).alias("fold_1_end"),
        percentile_approx("event_epoch", 2.0 / 3.0, 10000).alias(
            "fold_2_end"
        ),
        percentile_approx("event_epoch", 5.0 / 6.0, 10000).alias(
            "fold_3_end"
        ),
    )
    fold_data = train.join(boundaries, "source")
    accuracies = []
    weighted_f1_scores = []

    for fold in range(NUM_CV_FOLDS):
        lower_bound = col("fold_{}_end".format(fold + 1))
        fold_train = fold_data.filter(col("event_epoch") <= lower_bound)
        validation_condition = col("event_epoch") > lower_bound
        if fold + 1 < NUM_CV_FOLDS:
            upper_bound = col("fold_{}_end".format(fold + 2))
            validation_condition = validation_condition & (
                col("event_epoch") <= upper_bound
            )
        validation = fold_data.filter(validation_condition)

        if not validation.take(1):
            raise ValueError(
                "Temporal cross-validation fold {} has no validation records".format(
                    fold + 1
                )
            )
        if fold_train.select("label").distinct().count() < 2:
            raise ValueError(
                "Temporal cross-validation fold {} training data must include "
                "both precipitation classes".format(fold + 1)
            )

        model = _build_pipeline().fit(fold_train)
        _, accuracy, weighted_f1 = _evaluate(model, validation)
        accuracies.append(accuracy)
        weighted_f1_scores.append(weighted_f1)
        print(
            "Temporal CV fold {}: accuracy={:.3f}, weighted F1={:.3f}".format(
                fold + 1, accuracy, weighted_f1
            )
        )

    return (
        sum(accuracies) / NUM_CV_FOLDS,
        sum(weighted_f1_scores) / NUM_CV_FOLDS,
    )


def main():
    parser = argparse.ArgumentParser()
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--sample-only",
        action="store_true",
        help="print a sample of cleaned data without training the model",
    )
    mode.add_argument(
        "--evaluate-saved-model",
        action="store_true",
        help="evaluate the saved model and write reports without retraining",
    )
    args = parser.parse_args()

    spark = (
        SparkSession.builder.appName("AllSourcesWeatherClassifier")
        .getOrCreate()
    )
    try:
        data = (
            _prepare_openmeteo(spark)
            .unionByName(_prepare_openweather(spark))
            .withColumn("event_epoch", unix_timestamp("event_time"))
        )
        humidity_is_valid = (
            col("humidity_pct").isNull()
            | col("humidity_pct").between(
                HUMIDITY_RANGE_PCT[0], HUMIDITY_RANGE_PCT[1]
            )
        )
        valid_rows = (
            col("event_epoch").isNotNull()
            & col("temperature_c").between(
                TEMPERATURE_RANGE_C[0], TEMPERATURE_RANGE_C[1]
            )
            & col("wind_speed_mps").between(
                WIND_SPEED_RANGE_MPS[0], WIND_SPEED_RANGE_MPS[1]
            )
            & humidity_is_valid
        )
        data = data.filter(valid_rows).dropDuplicates()
        print("Sample of cleaned data:")
        data.select(
            "source",
            "event_time",
            "temperature_c",
            "wind_speed_mps",
            "humidity_pct",
            "label",
        ).orderBy("event_time").show(10, truncate=False)
        if args.sample_only:
            return

        cutoffs = data.groupBy("source").agg(
            percentile_approx("event_epoch", 0.8, 10000).alias("split_epoch")
        )
        split_data = (
            data.join(cutoffs, "source")
            .withColumn(
                "split",
                when(col("event_epoch") <= col("split_epoch"), "train").otherwise(
                    "test"
                ),
            )
            .cache()
        )

        source_split_counts = split_data.groupBy("source", "split").count().collect()
        counts = {
            (row["source"], row["split"]): row["count"]
            for row in source_split_counts
        }
        for source in SOURCES:
            if not counts.get((source, "train")) or not counts.get((source, "test")):
                raise ValueError(
                    "{} needs records in both the train and test sets".format(
                        source
                    )
                )

        train_count = sum(
            count
            for (source, split), count in counts.items()
            if split == "train"
        )
        test_count = sum(
            count
            for (source, split), count in counts.items()
            if split == "test"
        )
        train = split_data.filter(col("split") == "train")
        test = split_data.filter(col("split") == "test")
        if train.select("label").distinct().count() < 2:
            raise ValueError(
                "Training data must include both precipitation classes"
            )

        if args.evaluate_saved_model:
            saved_row = spark.read.json(RESULTS_PATH).first()
            saved_metrics = saved_row.asDict() if saved_row else {}
            if (
                saved_metrics.get("cv_accuracy") is None
                or saved_metrics.get("cv_weighted_f1") is None
            ):
                raise ValueError(
                    "Saved cross-validation metrics are required to evaluate "
                    "the saved model"
                )
            cv_accuracy = float(saved_metrics["cv_accuracy"])
            cv_weighted_f1 = float(saved_metrics["cv_weighted_f1"])
            training_seconds = saved_metrics.get("training_seconds")
            model = PipelineModel.load(MODEL_PATH)
        else:
            cv_accuracy, cv_weighted_f1 = _cross_validate(train)
            fit_start = time.perf_counter()
            model = _build_pipeline().fit(train)
            training_seconds = time.perf_counter() - fit_start
        predictions = model.transform(test).cache()
        metrics, confusion, roc_points = _test_metrics(predictions)
        weighted_f1 = MulticlassClassificationEvaluator(
            labelCol="label",
            predictionCol="prediction",
            metricName="f1",
        ).evaluate(predictions)
        metrics["weighted_f1"] = float(weighted_f1)
        if training_seconds is not None:
            metrics["training_seconds"] = float(training_seconds)
        metrics["cv_accuracy"] = float(cv_accuracy)
        metrics["cv_weighted_f1"] = float(cv_weighted_f1)
        metrics["training_records"] = train_count
        metrics["test_records"] = test_count
        _write_evaluation_outputs(metrics, confusion, roc_points)

        if not args.evaluate_saved_model:
            model.write().overwrite().save(MODEL_PATH)
        spark.createDataFrame([metrics]).coalesce(1).write.mode(
            "overwrite"
        ).json(RESULTS_PATH)

        print("Records by source and split:")
        for source in SOURCES:
            print(
                "{}: train={}, test={}".format(
                    source,
                    counts[(source, "train")],
                    counts[(source, "test")],
                )
            )
        print("Combined training records: {}".format(train_count))
        print("Combined test records: {}".format(test_count))
        print("Test accuracy: {:.3f}".format(metrics["accuracy"]))
        print("Test precision: {:.3f}".format(metrics["precision"]))
        print("Test recall: {:.3f}".format(metrics["recall"]))
        print("Test F1: {:.3f}".format(metrics["f1"]))
        print("Test weighted F1: {:.3f}".format(weighted_f1))
        print("Test probability RMSE: {:.3f}".format(metrics["probability_rmse"]))
        print("Test ROC AUC: {:.3f}".format(metrics["roc_auc"]))
        if training_seconds is not None:
            print(
                "Final Spark model fit time: {:.2f} seconds".format(
                    training_seconds
                )
            )
        elif args.evaluate_saved_model:
            print("Final Spark model fit time: not recorded in saved metrics")
        print("Mean temporal CV accuracy: {:.3f}".format(cv_accuracy))
        print("Mean temporal CV weighted F1: {:.3f}".format(cv_weighted_f1))
        print("Test confusion counts by source (actual, predicted):")
        predictions.groupBy("source", "label", "prediction").count().orderBy(
            "source", "label", "prediction"
        ).show(100, False)
        print("Evaluation CSV and SVG graphs saved to {}".format(EVALUATION_OUTPUT_DIR))
        if not args.evaluate_saved_model:
            print("Saved model to {}".format(MODEL_PATH))
        print("Saved metrics to {}".format(RESULTS_PATH))
        predictions.unpersist()
        split_data.unpersist()
    finally:
        spark.stop()


if __name__ == "__main__":
    main()
