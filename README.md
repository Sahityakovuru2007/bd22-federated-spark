# Large-Scale Non-IID Simulation and Heterogeneity-Aware Aggregation (`HetAware_Full`) using Apache Spark MLlib

**Author:** Sahitya Kovuru (`CH.SC.U4AIE24039`)  
**Institution:** Department of Computer Science & Engineering (Artificial Intelligence), Amrita Vishwa Vidyapeetham, Chennai  

## Overview
This repository implements an end-to-end distributed Federated Learning (FL) benchmarking framework built on **Apache Spark (PySpark 3.5.5)** and **Spark MLlib**. It evaluates standard **FedAvg** against a proposed **Heterogeneity-Aware Aggregation (`HetAware_Full`)** mechanism on the real-world **UCI N-BaIoT (115-feature IoT botnet traffic)** dataset under controlled Dirichlet Non-IID partitioning ($\alpha \in \{0.5, 0.1\}$), heterogeneous feature noise, label noise, and intermittent client stragglers.

## Aggregation Formulation (`HetAware_Full`)
At communication round $t$, each participating client $k \in \mathcal{S}_t$ transmits its local parameter update $\Delta \mathbf{W}_k^{(t)} = \mathbf{W}_k^{(t)} - \mathbf{W}_g^{(t-1)}$. Rather than weighting solely by sample count $n_k$, `HetAware_Full` computes a composite trust weight:

$$w_k^{(t)} \propto \underbrace{\max\left(0.05,\; \frac{\cos(\Delta \mathbf{W}_k^{(t)}, \tilde{\Delta \mathbf{W}}^{(t)}) + 1}{2}\right)}_{\text{Gradient Cosine Alignment}} \times \underbrace{\exp(-\lambda \tau_k^{(t)})}_{\text{Staleness Freshness}} \times \underbrace{\frac{1}{1 + \sigma(\mathbf{X}_k)}}_{\text{Noise Attenuation}}$$

where $\tilde{\Delta \mathbf{W}}^{(t)}$ is the coordinate-wise median update across active clients and $\tau_k^{(t)}$ tracks participation staleness.

## Dataset & Experimental Setup
- **Dataset:** UCI N-BaIoT (`1.benign.csv`, `1.mirai.scan.csv`, `1.mirai.syn.csv`, `2.gafgyt.combo.csv`, `2.gafgyt.udp.csv`) — 5 traffic classes, **115 statistical network features** standardized via Spark MLlib `StandardScaler`.
- **Execution Engine:** Apache Spark `local[*]` (16 worker threads), `LogisticRegression` (Multinomial L-BFGS), 15 communication rounds across 34,000+ Spark stages.

## Experimental & Ablation Results

| Dirichlet $\alpha$ | Method | Centralised (%) | Final Global Acc (%) | Client Fairness Std (%) | Worst-10% Acc (%) | Rounds to Target | Total Comm (KB) |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| 0.5 | `FedAvg` | 99.78 | 30.12 | 24.40 | 0.84 | >15 | 1631.25 |
| 0.5 | `HetAware_Full` | 99.78 | **31.67** | **23.66** | **2.14** | >15 | 2039.06 |
| 0.1 | `FedAvg` | 99.78 | 24.39 | 28.20 | 0.00 | >15 | 1413.75 |
| 0.1 | `Ablation_AlignOnly` | 99.78 | 24.43 | 36.59 | 0.00 | >15 | 2039.06 |
| 0.1 | `Ablation_NoFreshness` | 99.78 | 24.43 | 33.14 | 0.00 | >15 | 2039.06 |
| 0.1 | `HetAware_Full` | 99.78 | **24.45** | 33.82 | 0.00 | >15 | 2039.06 |

## Convergence & Ablation Visualization
![N-BaIoT Ablation Convergence](bd22_ablation_convergence.png)

## Repository Structure
- `bd22_full_novelty.py`: Full-scale 115-feature N-BaIoT Spark MLlib federated simulation & ablation benchmark.
- `bd22_simulator.py`: Baseline federated simulator prototype.
- `test_spark.py`: PySpark environment and MLlib sanity verification script.
- `bd22_novelty_ablation_results.csv`: Recorded benchmark metrics across $\alpha=0.5$ and $\alpha=0.1$.
- `bd22_ablation_convergence.png`: Multi-regime convergence and ablation plot.

## How to Run
```bash
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
# Place the 5 N-BaIoT CSV files inside data/
python bd22_full_novelty.py


