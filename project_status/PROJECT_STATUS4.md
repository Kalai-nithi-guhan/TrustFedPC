# TrustFedPC — Final Year Project Status (Antigravity Tracking — Part 4)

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

## 4. Completed Milestones & Experimental Results

### 📊 Task 4 Experimental Comparison Table (10 Rounds, PathMNIST non-IID α=0.5)

| Metric | Clean Baseline (`trustfedpc_none_m0.0_stable`) | Plain FedPC under Attack (`fedpc_labelflip_m0.1`) | TrustFedPC under Attack (`trustfedpc_labelflip_m0.1`) | Robustness Gain (Δ) |
|---|---|---|---|---|
| **Best Round Accuracy** | 79.03% (R8) | 76.07% (R8) | **82.12%** (R8) | **+6.05%** |
| **Final Round Accuracy** | 72.93% (R10) | 71.60% (R10) | **81.29%** (R10) | **+9.69%** |
| **Final Round Macro F1** | 67.88% (R10) | 67.07% (R10) | **75.70%** (R10) | **+8.63%** |
| **Final Round Macro Precision** | 72.29% (R10) | 73.09% (R10) | **78.06%** (R10) | **+4.97%** |
| **Final Round Macro Recall** | 70.91% (R10) | 70.28% (R10) | **77.31%** (R10) | **+7.03%** |
| **Malicious Client Trust (C8)** | N/A (clean) | 0.778 (unweighted) | **0.773** (downweighted) | **-0.105 vs honest peers** |
| **Honest Peer Trust Range** | [0.830, 0.935] | [0.875, 0.939] | **[0.837, 0.890]** (Mean: 0.878) | Distinct separation |
| **Best vs Final Gap** | 6.10% (shrunk from 15.64%) | 4.47% | **0.83%** (highly stable) | Stabilized |
| **Cluster Churn Rate (late)** | 0.20 | 0.10 | **0.00** | Zero churn at convergence |

---

## 5. Artifacts Generated

1. `results/fedavg_none_m0.0.json`, `results/fedavg_none_m0.0.pth`
2. `results/fedpc_none_m0.0.json`, `results/fedpc_cluster<k>_none_m0.0.pth`
3. `results/fedpc_none_m0.0_contrastive.json`, `results/fedpc_cluster<k>_none_m0.0_contrastive.pth`
4. `results/trustfedpc_none_m0.0.json`
5. `results/trustfedpc_none_m0.0_stable.json`
6. `results/trustfedpc_labelflip_m0.1.json`
7. `results/fedpc_labelflip_m0.1.json`
