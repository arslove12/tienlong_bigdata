import argparse
import time
import pandas as pd
import numpy as np


# =========================
# CONFIG
# =========================
class Config:
    MAX_FARE_PER_KM = 50


# =========================
# LOAD DATA
# =========================
def load_data(path, max_rows=None):
    df = pd.read_parquet(path)

    if max_rows:
        df = df.head(max_rows)

    df.columns = [c.lower() for c in df.columns]

    df["pickup_datetime"] = pd.to_datetime(df["tpep_pickup_datetime"], errors="coerce")
    df["fare_amount"] = pd.to_numeric(df["fare_amount"], errors="coerce")
    df["trip_distance"] = pd.to_numeric(df["trip_distance"], errors="coerce")

    df = df.dropna()
    df = df.sort_values("pickup_datetime")

    return df


# =========================
# FEATURE ENGINEERING
# =========================
def add_features(df):
    df = df.copy()

    df["fare_per_km"] = np.where(
        df["trip_distance"] > 0,
        df["fare_amount"] / df["trip_distance"],
        np.nan
    )

    return df


# =========================
# ANOMALY DETECTION
# =========================
def detect_anomaly(df):
    df = df.copy()

    conditions = [
        df["fare_amount"] <= 0,
        df["trip_distance"] <= 0,
        df["fare_per_km"] > Config.MAX_FARE_PER_KM
    ]

    df["anomaly_reason"] = np.select(
        conditions,
        ["non_positive_fare", "non_positive_distance", "fare_per_km_high"],
        default="normal"
    )

    return df[df["anomaly_reason"] != "normal"]


# =========================
# STREAMING SIMULATION
# =========================
def stream_processing(df, batch_size):
    all_anomalies = pd.DataFrame()
    metrics = []

    print("🚀 START STREAMING...", flush=True)

    start_time = time.time()

    for i in range(0, len(df), batch_size):
        batch = df.iloc[i:i+batch_size].copy()
        batch = add_features(batch)

        anomalies = detect_anomaly(batch)

        if not anomalies.empty:
            all_anomalies = pd.concat([all_anomalies, anomalies], ignore_index=True)

        # SAVE anomalies realtime
        all_anomalies.to_csv("anomalies_output.csv", index=False)

        # SAVE metrics realtime
        metrics.append({
            "batch_id": i // batch_size,
            "rows": len(batch),
            "anomalies": len(anomalies),
            "total_anomalies": len(all_anomalies),
            "timestamp": time.time()
        })
        pd.DataFrame(metrics).to_csv("metrics_streaming.csv", index=False)

        print(f"[Batch {i}] Rows: {len(batch)} | Total anomalies: {len(all_anomalies)}", flush=True)

        time.sleep(1)

    total_time = time.time() - start_time

    print("\n📊 STREAMING SUMMARY")
    print(f"Total time: {total_time:.2f}s")
    print(f"Throughput: {len(df)/total_time:.2f} rows/sec")
    print(f"Total anomalies: {len(all_anomalies)}")

    return all_anomalies


# =========================
# BASELINE (slow)
# =========================
def baseline(df):
    start = time.time()
    anomalies = []

    for _, row in df.iterrows():
        if (
            row["fare_amount"] <= 0 or
            row["trip_distance"] <= 0 or
            (row["trip_distance"] > 0 and row["fare_amount"]/row["trip_distance"] > Config.MAX_FARE_PER_KM)
        ):
            anomalies.append(row)

    total_time = time.time() - start
    return total_time, len(anomalies)


# =========================
# OPTIMIZED (vectorized)
# =========================
def optimized(df):
    start = time.time()

    result = df[
        (df["fare_amount"] <= 0) |
        (df["trip_distance"] <= 0) |
        (df["trip_distance"] > 0) & ((df["fare_amount"] / df["trip_distance"]) > Config.MAX_FARE_PER_KM)
    ]

    count = len(result)  # force compute
    elapsed = time.time() - start

    return max(elapsed, 1e-6), count


# =========================
# MAIN
# =========================
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True)
    parser.add_argument("--batch-size", type=int, default=5000)
    parser.add_argument("--max-rows", type=int, default=None)
    args = parser.parse_args()

    print("📥 LOADING DATA...")
    df = load_data(args.input, args.max_rows)

    print(f"📊 TOTAL ROWS: {len(df)}")

    # STREAMING
    anomalies = stream_processing(df, args.batch_size)

    # BENCHMARK
    print("\n⚡ RUNNING PERFORMANCE TEST...\n")

    t1, a1 = baseline(df)
    t2, a2 = optimized(df)

    print("===== PERFORMANCE =====")
    print(f"Baseline  : {t1:.4f}s | anomalies: {a1}")
    print(f"Optimized : {t2:.6f}s | anomalies: {a2}")

    if t2 > 0:
        print(f"Speedup   : {t1/t2:.2f}x")
    else:
        print("Speedup   : ∞ (optimized quá nhanh)")

    # SAVE benchmark metrics
    metrics = pd.DataFrame([
        {"mode": "baseline", "time": t1, "anomalies": a1},
        {"mode": "optimized", "time": t2, "anomalies": a2}
    ])
    metrics.to_csv("metrics_performance.csv", index=False)

    print("\n📁 Saved:")
    print("- anomalies_output.csv")
    print("- metrics_streaming.csv")
    print("- metrics_performance.csv")

    print("\n✅ DONE")


if __name__ == "__main__":
    main()