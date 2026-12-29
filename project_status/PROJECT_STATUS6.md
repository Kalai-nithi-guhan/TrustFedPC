# TrustFedPC — Final Year Project Status (Antigravity Tracking — Part 6)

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

## 4. Completed Milestones & Full Experimental Grid Comparison

### 📊 Comprehensive Method Comparison Table (10 Rounds, PathMNIST non-IID α=0.5)

| Malicious Fraction ($m$) | Attacked Clients | Metric Type | Plain FedPC Baseline | TrustFedPC Part A (Raw Trust) | TrustFedPC Part B (EMA $\alpha=0.3$ + $\tau=0.5$) | Key Observations & Analysis |
|---|---|---|---|---|---|---|
| **$m = 0.1$ (10%)** | `[8]` | **Final (R10)**<br>Best (Peak) | 71.60%<br>76.07% | **81.29%**<br>**82.12%** | 63.10%<br>69.73% | Part A was superior (+9.69% lead). In Part B, EMA inertia dampened the sharp drop in raw trust. |
| **$m = 0.2$ (20%)** | `[6, 7]` | **Final (R10)**<br>Best (Peak) | 61.15%<br>75.54% | 66.93%<br>70.01% | **72.92%**<br>**72.92%** | **Part B is best (+11.77% over FedPC).** EMA smoothing stabilized aggregation weights effectively. |
| **$m = 0.3$ (30%)** | `[5, 6, 9]` | **Final (R10)**<br>Best (Peak) | 61.90%<br>61.90% | 43.07%<br>63.55% | 51.58%<br>**70.30%** | **Partially fixed.** Peak accuracy improved to **70.30%** (R6), but $\tau=0.5$ did not trigger hard rejection. |

---

## 5. Artifacts Generated

1. `results/trustfedpc_none_m0.0_stable.json`
2. `results/trustfedpc_labelflip_m0.1.json`, `results/fedpc_labelflip_m0.1.json`
3. `results/trustfedpc_labelflip_m0.2.json`, `results/fedpc_labelflip_m0.2.json`
4. `results/trustfedpc_labelflip_m0.3.json`, `results/fedpc_labelflip_m0.3.json`
5. `results/trustfedpc_labelflip_m0.1_v2.json`
6. `results/trustfedpc_labelflip_m0.2_v2.json`
7. `results/trustfedpc_labelflip_m0.3_v2.json`
