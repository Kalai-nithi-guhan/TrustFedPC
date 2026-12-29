# TrustFedPC — Final Year Project Status (Antigravity Tracking — Part 7)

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

## 4. Completed Milestones & Full Experimental Grid Evolution

### 📊 Comprehensive Multi-Generation Comparison Table (10 Rounds, PathMNIST non-IID α=0.5)

| Malicious Fraction ($m$) | Attacked Clients | Plain FedPC Baseline Final [Best] | Task 5: TrustFedPC Part A (Raw Trust) Final [Best] | Task 6: TrustFedPC Part B (Symmetric EMA) Final [Best] | Task 7: TrustFedPC Part C (Asymmetric EMA + Z-score Rejection) Final [Best] |
|---|---|---|---|---|---|
| **$m = 0.1$ (10%)** | `[8]` | 71.60% [76.07%] | **81.29%** [**82.12%**] | 63.10% [69.73%] | **59.93%** [**80.59%**] |
| **$m = 0.2$ (20%)** | `[6, 7]` | 61.15% [75.54%] | 66.93% [70.01%] | **72.92%** [**72.92%**] | **67.80%** [**72.96%**] |
| **$m = 0.3$ (30%)** | `[5, 6, 9]` | **61.90%** [61.90%] | 43.07% [63.55%] | 51.58% [70.30%] | **55.62%** [**73.66%**] |

---

## 5. Artifacts Generated

1. `results/trustfedpc_labelflip_m0.1_v3.json`
2. `results/trustfedpc_labelflip_m0.2_v3.json`
3. `results/trustfedpc_labelflip_m0.3_v3.json`
