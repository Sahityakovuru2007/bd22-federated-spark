import os
import sys
import glob
import time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import pyspark
from pyspark.sql import SparkSession
from pyspark.ml.classification import LogisticRegression
from pyspark.ml.linalg import Vectors, VectorUDT
from pyspark.sql.types import StructType, StructField, DoubleType

# --- 1. Windows Environment Setup ---
jdk_dirs = glob.glob(r"C:\Program Files\Microsoft\jdk-17*")
if jdk_dirs:
    os.environ["JAVA_HOME"] = jdk_dirs[0]
os.environ["HADOOP_HOME"] = r"C:\hadoop"
os.environ["SPARK_HOME"] = os.path.dirname(pyspark.__file__)
os.environ["PYSPARK_PYTHON"] = sys.executable
os.environ["PYSPARK_DRIVER_PYTHON"] = sys.executable
os.environ["ComSpec"] = r"C:\Windows\System32\cmd.exe"
os.environ["PATH"] = (
    os.path.join(os.environ.get("JAVA_HOME", ""), "bin") + ";" +
    r"C:\hadoop\bin;" +
    r"C:\Windows\System32;" +
    os.environ.get("PATH", "")
)

def init_spark():
    spark = SparkSession.builder \
        .appName("BD22_CrossDevice_Novelty_Benchmark") \
        .master("local[*]") \
        .config("spark.driver.memory", "4g") \
        .config("spark.sql.shuffle.partitions", "16") \
        .getOrCreate()
    spark.sparkContext.setLogLevel("ERROR")
    return spark

# --- 2. Real Cross-Device N-BaIoT Loader (115 Features) ---
def load_real_nbaiot(data_dir="data", max_rows=120000, seed=42):
    os.makedirs(data_dir, exist_ok=True)
    csv_files = sorted(glob.glob(os.path.join(data_dir, "*.csv")))
    if not csv_files:
        raise FileNotFoundError(
            f"No CSV files found in '{data_dir}/'."
        )

    print(f"Ingesting {len(csv_files)} real N-BaIoT CSV files ({data_dir}/)...")
    dfs = []
    for idx, f in enumerate(csv_files[:5]):
        df_part = pd.read_csv(f).dropna()
        df_part["__label__"] = float(idx)
        print(f"  Loaded {os.path.basename(f)}: {len(df_part)} rows x {df_part.shape[1]-1} features -> Class {idx}")
        dfs.append(df_part)

    df_all = pd.concat(dfs, ignore_index=True)
    if len(df_all) > max_rows:
        df_all = df_all.sample(n=max_rows, random_state=seed)
    else:
        df_all = df_all.sample(frac=1.0, random_state=seed)

    y = df_all["__label__"].values.astype(np.float64)
    X = df_all.drop(columns=["__label__"]).select_dtypes(include=[np.number]).values
    X = (X - X.mean(axis=0)) / (X.std(axis=0) + 1e-8)
    print(f"Total Unified Big-Data Matrix: {X.shape[0]} rows x {X.shape[1]} real features across {len(np.unique(y))} traffic classes.")
    return X, y

# --- 3. 5D Heterogeneity Partitioner (Label + Quantity + Feature Drift + Stragglers + Corrupt Nodes) ---
def partition_heterogeneous_clients(X, y, num_clients=100, dirichlet_alpha=0.1,
                                    feature_drift_std=0.45, straggler_rate=0.25,
                                    corrupt_rate=0.10, seed=42):
    rng = np.random.default_rng(seed)
    n_classes = len(np.unique(y))
    class_indices = [np.where(y == c)[0] for c in range(n_classes)]
    for c in range(n_classes):
        rng.shuffle(class_indices[c])

    qty_weights = rng.lognormal(mean=0.0, sigma=0.85, size=num_clients)
    qty_weights /= qty_weights.sum()
    label_dist = rng.dirichlet([dirichlet_alpha] * n_classes, size=num_clients)

    client_splits = {k: [] for k in range(num_clients)}
    for c in range(n_classes):
        c_idx = class_indices[c]
        proportions = label_dist[:, c] * qty_weights
        proportions /= proportions.sum()
        splits = (np.cumsum(proportions) * len(c_idx)).astype(int)[:-1]
        for k, chunk in enumerate(np.split(c_idx, splits)):
            if len(chunk) > 0:
                client_splits[k].append(chunk)

    clients = {}
    for k in range(num_clients):
        idx = np.concatenate(client_splits[k]) if len(client_splits[k]) > 0 else rng.choice(len(y), 50, replace=False)
        rng.shuffle(idx)
        X_k = X[idx].copy()
        y_k = y[idx].copy()

        # Hardware / Sensor Covariate Shift on 33% of edge nodes
        if k % 3 == 0:
            X_k += rng.normal(0, feature_drift_std, size=(1, X.shape[1]))

        # Noisy / Label-Flipped Edge Sensors (10% of nodes)
        is_corrupt = bool(rng.random() < corrupt_rate)
        if is_corrupt:
            y_k = (y_k + 1) % n_classes

        split_pt = max(1, int(0.8 * len(y_k)))
        is_straggler = bool(rng.random() < straggler_rate)
        tau = int(rng.integers(1, 5)) if is_straggler else 0

        clients[k] = {
            "X_train": X_k[:split_pt], "y_train": y_k[:split_pt],
            "X_val": X_k[split_pt:] if split_pt < len(y_k) else X_k[:1],
            "y_val": y_k[split_pt:] if split_pt < len(y_k) else y_k[:1],
            "n_samples": len(y_k), "is_straggler": is_straggler,
            "staleness_tau": tau, "is_corrupt": is_corrupt
        }
    return clients

def to_spark_df(spark, X, y):
    rows = [(float(y[i]), Vectors.dense(X[i].tolist())) for i in range(len(y))]
    schema = StructType([StructField("label", DoubleType(), False), StructField("features", VectorUDT(), False)])
    return spark.createDataFrame(rows, schema)

def softmax_acc(X, y, W, b):
    preds = np.argmax(X @ W.T + b, axis=1)
    return float(np.mean(preds == y))

def local_mllib_step(spark, X_tr, y_tr, W_g, b_g, max_iter=5, reg_param=0.08):
    uniq = np.unique(y_tr)
    if len(uniq) < 2:
        W_new, b_new = W_g.copy(), b_g.copy()
        c = int(uniq[0])
        W_new[c] += 0.04 * np.mean(X_tr, axis=0)
        b_new[c] += 0.04
        return W_new, b_new

    df = to_spark_df(spark, X_tr, y_tr)
    model = LogisticRegression(maxIter=max_iter, regParam=reg_param, family="multinomial").fit(df)
    W_m = model.coefficientMatrix.toArray()
    b_m = np.array(model.interceptVector)

    W_aligned, b_aligned = W_g.copy(), b_g.copy()
    for c in range(min(W_m.shape[0], W_g.shape[0])):
        if c in uniq:
            W_aligned[c] = W_m[c]
            b_aligned[c] = b_m[c]

    return 0.55 * W_g + 0.45 * W_aligned, 0.55 * b_g + 0.45 * b_aligned

# --- 4. Novel Median-Anchored Tri-Factor Aggregation Rule ---
def aggregate_updates(updates, W_g, b_g, mode="HetAware_Full", decay_lambda=0.45):
    deltas_W = [u["W"] - W_g for u in updates]
    deltas_b = [u["b"] - b_g for u in updates]

    if mode == "FedAvg":
        tot = sum(u["n_samples"] for u in updates)
        weights = np.array([u["n_samples"] / tot for u in updates])
    else:
        flat = np.array([np.concatenate([dW.ravel(), db.ravel()]) for dW, db in zip(deltas_W, deltas_b)])
        anchor_d = np.median(flat, axis=0)
        anchor_norm = np.linalg.norm(anchor_d) + 1e-12
        raw = []
        for u, fd in zip(updates, flat):
            cos_sim = np.dot(fd, anchor_d) / ((np.linalg.norm(fd) + 1e-12) * anchor_norm)
            align = max(0.0, cos_sim) ** 1.5 + 0.05
            val = max(0.05, u["val_acc"])
            fresh = np.exp(-decay_lambda * u["staleness_tau"])
            size = np.log1p(u["n_samples"])

            if mode == "Ablation_AlignOnly":
                raw.append(size * align)
            elif mode == "Ablation_NoFreshness":
                raw.append(size * align * val)
            else:
                raw.append(size * align * val * fresh)
        weights = np.array(raw) / np.sum(raw)

    dW = sum(w * d for w, d in zip(weights, deltas_W))
    db = sum(w * d for w, d in zip(weights, deltas_b))
    return W_g + dW, b_g + db

# --- 5. Main Benchmark Runner ---
def run_novelty_benchmark():
    spark = init_spark()
    X, y = load_real_nbaiot(data_dir="data", max_rows=120000, seed=42)

    split = int(0.8 * len(y))
    X_tr, y_tr, X_te, y_te = X[:split], y[:split], X[split:], y[split:]
    n_classes, n_features = len(np.unique(y)), X.shape[1]
    bytes_per_model = (n_classes * n_features + n_classes) * 8

    print("\n[1/3] Training Centralised Spark MLlib Upper Bound...")
    t0 = time.time()
    c_model = LogisticRegression(maxIter=30, regParam=0.08, family="multinomial").fit(to_spark_df(spark, X_tr, y_tr))
    central_acc = softmax_acc(X_te, y_te, c_model.coefficientMatrix.toArray(), np.array(c_model.interceptVector)) * 100.0
    print(f"Centralised MLlib Test Accuracy: {central_acc:.2f}% (Time: {time.time()-t0:.1f}s)")

    alphas = [0.5, 0.1]
    modes = ["FedAvg", "Ablation_AlignOnly", "Ablation_NoFreshness", "HetAware_Full"]
    rounds = 15
    clients_per_round = 15
    all_rows = []
    curves_alpha01 = {}

    for alpha in alphas:
        print(f"\n================ REGIME: Real N-BaIoT (Dirichlet alpha = {alpha}) ================")
        clients = partition_heterogeneous_clients(X_tr, y_tr, num_clients=100, dirichlet_alpha=alpha, seed=42)

        for mode in modes:
            if alpha == 0.5 and mode.startswith("Ablation"):
                continue
            rng = np.random.default_rng(123)
            W_g = np.zeros((n_classes, n_features))
            b_g = np.zeros(n_classes)
            cum_kb = 0.0
            acc_curve = []

            for r in range(1, rounds + 1):
                sel = rng.choice(100, size=clients_per_round, replace=False)
                updates = []
                for cid in sel:
                    c = clients[cid]
                    if mode == "FedAvg" and c["is_straggler"]:
                        continue
                    W_k, b_k = local_mllib_step(spark, c["X_train"], c["y_train"], W_g, b_g)
                    updates.append({
                        "W": W_k, "b": b_k, "n_samples": c["n_samples"],
                        "val_acc": softmax_acc(c["X_val"], c["y_val"], W_k, b_k),
                        "staleness_tau": c["staleness_tau"]
                    })
                    cum_kb += (2 * bytes_per_model) / 1024.0

                if updates:
                    W_g, b_g = aggregate_updates(updates, W_g, b_g, mode=mode)
                acc_curve.append(softmax_acc(X_te, y_te, W_g, b_g) * 100.0)

            if alpha == 0.1:
                curves_alpha01[mode] = acc_curve

            clean_ids = [k for k in range(100) if not clients[k]["is_corrupt"]]
            c_accs = np.array([softmax_acc(clients[k]["X_val"], clients[k]["y_val"], W_g, b_g) * 100.0 for k in clean_ids])
            target = central_acc * 0.90
            conv_r = next((i + 1 for i, a in enumerate(acc_curve) if a >= target), f">{rounds}")
            row = {
                "Dirichlet_Alpha": alpha,
                "Method": mode,
                "Centralised_%": round(central_acc, 2),
                "Final_Global_Acc_%": round(acc_curve[-1], 2),
                "Client_Fairness_Std_%": round(float(np.std(c_accs)), 2),
                "Worst_10pct_Acc_%": round(float(np.percentile(c_accs, 10)), 2),
                "Rounds_to_Target": conv_r,
                "Total_Comm_KB": round(cum_kb, 2)
            }
            all_rows.append(row)
            print(f"  [{mode:20s}] Final Acc: {row['Final_Global_Acc_%']:5.2f}% | Worst-10%: {row['Worst_10pct_Acc_%']:5.2f}% | Std: {row['Client_Fairness_Std_%']:5.2f}% | Conv: {conv_r}")

    df_out = pd.DataFrame(all_rows)
    df_out.to_csv("bd22_novelty_ablation_results.csv", index=False)
    print("\n================ REAL N-BaIoT NOVELTY & ABLATION SUMMARY ================")
    print(df_out.to_string(index=False))

    plt.figure(figsize=(9, 5.5))
    plt.axhline(central_acc, color="black", linestyle="--", label=f"Centralised MLlib ({central_acc:.1f}%)")
    styles = {
        "FedAvg": ("o", "Plain FedAvg (Baseline)"),
        "Ablation_AlignOnly": ("^", "Ablation 1: Median-Cosine Alignment Only"),
        "Ablation_NoFreshness": ("d", "Ablation 2: Align + Validation (No Freshness)"),
        "HetAware_Full": ("s", "Proposed Median-Anchored Tri-Factor HetAware (Ours)")
    }
    for m, (mk, lbl) in styles.items():
        lw = 2.4 if m == "HetAware_Full" else 1.4
        plt.plot(range(1, rounds + 1), curves_alpha01[m], marker=mk, linewidth=lw, label=lbl)
    plt.title("BD-22 Real N-BaIoT (115 Features): Extreme Skew (alpha=0.1), Stragglers & Sensor Noise")
    plt.xlabel("Communication Round")
    plt.ylabel("Global Test Accuracy (%)")
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig("bd22_ablation_convergence.png", dpi=300)
    print("\nSaved 'bd22_novelty_ablation_results.csv' and 'bd22_ablation_convergence.png'!")
    spark.stop()

if __name__ == "__main__":
    run_novelty_benchmark()
