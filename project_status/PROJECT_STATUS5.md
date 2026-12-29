# TrustFedPC — Final Year Project Status (Antigravity Tracking — Part 5)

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

### 📊 Task 5 Label-Flipping Attack Scalability Grid ($m \in \{0.1, 0.2, 0.3\}$, 10 Rounds)

| Malicious Fraction ($m$) | Attacked Clients | Metric Type | Plain FedPC Accuracy | TrustFedPC Accuracy | Robustness Gap (Δ) | Mean Honest Trust | Malicious Trust | Separation Margin |
|---|---|---|---|---|---|---|---|---|
| **$m = 0.1$ (10%)** | `[8]` | **Final (R10)**<br>Best (Peak) | 71.60%<br>76.07% | **81.29%**<br>**82.12%** | **+9.69%**<br>**+6.05%** | 0.878 | 0.773 | **0.105** (Clear detection) |
| **$m = 0.2$ (20%)** | `[6, 7]` | **Final (R10)**<br>Best (Peak) | 61.15%<br>75.54% | **66.93%**<br>70.01% | **+5.78%**<br>-5.53% | 0.870 | C7: 0.817<br>C6: 1.000* | **0.053** (Attenuated)<br>*C6 singleton fallback |
| **$m = 0.3$ (30%)** | `[5, 6, 9]` | **Final (R10)**<br>Best (Peak) | 61.90%<br>61.90% | 43.07%<br>**63.55%** | -18.83%<br>**+1.65%** | 0.890 | C5: 0.842<br>C6: 0.836<br>C9: 0.877 | **0.039** (Gamed centroid) |

---

## 5. Artifacts Generated

1. `results/trustfedpc_none_m0.0_stable.json`
2. `results/trustfedpc_labelflip_m0.1.json`
3. `results/fedpc_labelflip_m0.1.json`
4. `results/trustfedpc_labelflip_m0.2.json`
5. `results/fedpc_labelflip_m0.2.json`
6. `results/trustfedpc_labelflip_m0.3.json`
7. `results/fedpc_labelflip_m0.3.json`
