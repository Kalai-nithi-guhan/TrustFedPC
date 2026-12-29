# TrustFedPC — Final Year Project Status (Antigravity Tracking — Part 3)

## 1. Project Summary

**Base paper:** "FedPC: An Efficient Prototype-Based Clustered Federated Learning on Medical Imaging" (Gao et al., IEEE JBHI, vol. 29, no. 10, Oct 2025).

**Proposed extension (this project):** TrustFedPC — adds a trust-aware security layer to FedPC: dynamic client trust scoring, prototype verification, anomaly/malicious-client detection, trust-aware client selection, and robust/secure aggregation.

**Research objective:** Determine whether adding trust-aware evaluation, prototype verification, anomaly detection, and trust-aware aggregation to FedPC improves robustness against malicious/poisoned clients while preserving FedPC's accuracy and communication-efficiency benefits.

**Required comparison:** FedAvg vs FedPC vs TrustFedPC, with and without malicious clients (0%, 10%, 20%, 30%), on accuracy/precision/recall/F1, communication cost, and security metrics (detection rate, false-positive rate, robustness under attack).

---

## 2. Hardware / Software Environment

- **GPU:** NVIDIA RTX 3050 Laptop GPU (confirmed active CUDA compute)
- **OS:** Windows
- **Project folder:** `D:\FINAL-YR-PROJECT`
- **Python executable:** `.\venv\Scripts\python.exe`
- **PyTorch:** `2.7.1+cu118` (GPU-enabled, device = `NVIDIA GeForce RTX 3050`)
- **Other packages:** `medmnist`, `matplotlib`, `scikit-learn`

---

## 3. Dataset & Non-IID Partition

- **Dataset:** MedMNIST — **PathMNIST** (colon pathology, 9 classes), image size 64×64.
- **Partition:** Dirichlet non-IID split (10 clients, α = 0.5, seed = 0) saved in `data/partition_c10_a0.5.pkl`.

---

## 4. Completed Milestones & Method Comparisons (Clean Runs, 10 Rounds)

### 📊 Comparative Performance Summary (PathMNIST non-IID α=0.5)

| Metric | FedPC Part A (No Contrastive) | FedPC Part B (+ Prototype InfoNCE) | TrustFedPC Part A (Trust-Aware Aggregation) |
|---|---|---|---|
| **Round 10 Overall Accuracy** | 73.76% | **79.02%** | 65.58% (Peaked at **81.22%** in Round 9) |
| **Round 10 Macro F1** | 69.63% | **74.29%** | 62.01% (Peaked at **76.54%** in Round 9) |
| **Round 10 Macro Precision** | 76.63% | **79.45%** | 69.92% (Peaked at **79.43%** in Round 9) |
| **Round 10 Macro Recall** | 71.81% | **74.44%** | 65.93% (Peaked at **76.48%** in Round 9) |
| **Trust Score Range (R10)** | N/A | N/A | **[0.845, 1.000]** (Mean: 0.903) |
| **Cluster Collapse Warning** | N/A | N/A | **True** (Cluster 0 had 1 client in R10) |

---

## 5. Artifacts Generated

1. `results/fedavg_none_m0.0.json`, `results/fedavg_none_m0.0.pth` — FedAvg baseline.
2. `results/fedpc_none_m0.0.json`, `results/fedpc_cluster<k>_none_m0.0.pth` — FedPC Part A.
3. `results/fedpc_none_m0.0_contrastive.json`, `results/fedpc_cluster<k>_none_m0.0_contrastive.pth` — FedPC Part B.
4. `results/trustfedpc_none_m0.0.json`, `results/trustfedpc_cluster<k>_none_m0.0.pth` — TrustFedPC Part A.
