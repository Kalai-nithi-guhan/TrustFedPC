# TrustFedPC — Final Year Project Status (Antigravity Tracking — Part 2)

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

### 📊 Comparative Performance Summary (10 Rounds, PathMNIST non-IID α=0.5)

| Metric | FedPC Part A (No Contrastive) | FedPC Part B (+ Prototype InfoNCE) | Improvement (Δ) |
|---|---|---|---|
| **Overall Accuracy** | **73.76%** | **79.02%** | **+5.26%** |
| **Macro F1 Score** | **69.63%** | **74.29%** | **+4.66%** |
| **Macro Precision** | 76.63% | 79.45% | +2.82% |
| **Macro Recall** | 71.81% | 74.44% | +2.63% |
| **Cluster 0 Accuracy** | 78.52% (3 clients) | 81.74% (8 clients) | +3.22% |
| **Cluster 1 Accuracy** | 72.58% (3 clients) | 47.72% (1 client) | - |
| **Cluster 2 Accuracy** | 69.32% (4 clients) | 64.71% (1 client) | - |
| **Avg Contrastive Loss** | N/A | 0.5360 (R10) vs 1.3008 (R2) | -58.8% loss convergence |

---

## 5. Artifacts Generated

1. `results/fedpc_none_m0.0.json` — FedPC Part A baseline metrics.
2. `results/fedpc_none_m0.0_contrastive.json` — FedPC Part B contrastive metrics.
3. `results/fedpc_cluster<k>_none_m0.0.pth` — Part A saved checkpoints.
4. `results/fedpc_cluster<k>_none_m0.0_contrastive.pth` — Part B saved checkpoints.
