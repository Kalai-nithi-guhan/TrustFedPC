# TrustFedPC — Final Year Project Status (Antigravity Tracking)

## 1. Project Summary

**Base paper:** "FedPC: An Efficient Prototype-Based Clustered Federated Learning on Medical Imaging" (Gao et al., IEEE JBHI, vol. 29, no. 10, Oct 2025).

**Proposed extension (this project):** TrustFedPC — adds a trust-aware security layer to FedPC: dynamic client trust scoring, prototype verification, anomaly/malicious-client detection, trust-aware client selection, and robust/secure aggregation.

**Research objective:** Determine whether adding trust-aware evaluation, prototype verification, anomaly detection, and trust-aware aggregation to FedPC improves robustness against malicious/poisoned clients while preserving FedPC's accuracy and communication-efficiency benefits.

**Required comparison:** FedAvg vs FedPC vs TrustFedPC, with and without malicious clients (0%, 10%, 20%, 30%), on accuracy/precision/recall/F1, communication cost, and security metrics (detection rate, false-positive rate, robustness under attack).

---

## 2. Hardware / Software Environment

- **GPU:** NVIDIA RTX 3050 Laptop GPU (68W / 75W, confirmed active CUDA compute)
- **OS:** Windows
- **Project folder:** `D:\FINAL-YR-PROJECT`
- **Python executable:** `.\venv\Scripts\python.exe` (run with `py` or `.\venv\Scripts\python.exe`)
- **PyTorch:** `2.7.1+cu118` (GPU-enabled, device = `NVIDIA GeForce RTX 3050`)
- **Other packages:** `medmnist`, `matplotlib`, `scikit-learn`

---

## 3. Dataset & Non-IID Partition

- **Dataset:** MedMNIST — **PathMNIST** (colon pathology, 9 classes), image size 64×64.
- **Location on disk:** `C:\Users\Admin\.medmnist\pathmnist_64.npz`
- **Splits:** train = 89,996 images, val = 10,004, test = 7,180.
- **Partition:** Dirichlet non-IID split (10 clients, α = 0.5, seed = 0) saved in `data/partition_c10_a0.5.pkl`.
- **Client Sample Counts:** `[12972, 9827, 12995, 5799, 5194, 12412, 3984, 8363, 7687, 10763]` (Total: 89,996).

---

## 4. Completed Milestones

### ✅ Step 1 — Environment Setup
GPU-enabled PyTorch confirmed working on RTX 3050.

### ✅ Step 2 — Dataset Download
PathMNIST downloaded and verified.

### ✅ Step 3 — Non-IID Client Partitioning
`partition.py` generated `data/partition_c10_a0.5.pkl` and `data/partition.png`.

### ✅ Step 4 — FedAvg Baseline Implementation
`fedavg.py` implemented and verified.
- **Clean baseline (20 rounds):** Accuracy = 86.82%, Precision = 82.78%, Recall = 82.96%, F1 = 82.33%.
- Saved to: `results/fedavg_none_m0.0.json`, `results/fedavg_none_m0.0.pth`.

### ✅ Step 5 — FedPC Part A Implementation (Prototype Extraction + Clustering + Cluster-wise Aggregation)
- Implemented in `fedpc.py`:
  1. **Penultimate-Layer Feature Extraction:** `ResNet18FedPC` exposes penultimate 512-dim features via `return_feat=True` while remaining 100% state-dict compatible with standard ResNet-18.
  2. **Class Prototype Extraction:** Per client, averages 512-dim penultimate features for each class present in that client's local partition.
  3. **Server-Side Summary Vector & Clustering:** Builds a $9 \times 512 = 4608$-dimensional concatenated class-prototype summary vector per client (zero-padded for absent classes) and performs K-Means clustering ($K=3$).
  4. **Cluster-Wise Aggregation:** Maintains $K=3$ independent cluster models; clients download starting weights from their assigned cluster model, train locally, and server aggregates updates only within each cluster (dataset-size weighted).
  5. **Cluster & Overall Evaluation:** Evaluates each cluster model on the full test set and computes an overall data-size-weighted metric.
  6. **Persistence:** Saves metrics to `results/fedpc_none_m0.0.json` and saved checkpoints for all cluster models `results/fedpc_cluster<k>_none_m0.0.pth`.

#### 10-Round Test Run Results (`fedpc_none_m0.0`):
- **Round 10 Overall Accuracy:** 73.76% (Macro F1: 69.63%, Macro Precision: 76.63%, Macro Recall: 71.81%)
- **Round 10 Per-Cluster Accuracy:**
  - Cluster 0 (3 clients: [0, 1, 5], 35,211 samples): **78.52%**
  - Cluster 1 (3 clients: [6, 7, 9], 23,110 samples): **72.58%**
  - Cluster 2 (4 clients: [2, 3, 4, 8], 31,675 samples): **69.32%**
- **Round 10 Client Assignments:** Client 0→C0, 1→C0, 2→C2, 3→C2, 4→C2, 5→C0, 6→C1, 7→C1, 8→C2, 9→C1.
- **Runtime:** ~35s / round (~6 mins total for 10 rounds).
