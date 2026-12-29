# TrustFedPC — Final Year Project Status (Antigravity Tracking — Part 11)

## 1. Task Objective & Execution Mode
- **Task:** Task 11 — Create a fast, presentable live demonstration script (`demo.py`).
- **Execution Mode:** In-session script development and verification on NVIDIA RTX 3050 Laptop GPU.
- **Constraints Maintained:** Zero modifications to base training modules (`fedavg.py`, `fedpc.py`, `trustfedpc.py`). `PROJECT_STATUS.md` untouched.

---

## 2. Live Demo Script Specification (`demo.py`)
- **Rounds:** 5 Federated Convergence Rounds.
- **Attack Scenario:** 10% Label-Flipping ($m=0.1$) targeting Client 8 ($y \leftarrow 8 - y$).
- **Defense Stack Demonstrated:**
  1. Penultimate ResNet-18 Prototype Feature Extraction.
  2. Prototype-Contrastive InfoNCE Loss ($\lambda = 0.5, \tau = 0.07$).
  3. Warm-Start K-Means Centroid Alignment ($K = 3$).
  4. Asymmetric EMA Trust Scoring ($\alpha_{down} = 0.7, \alpha_{up} = 0.2$).
  5. Cluster Z-Score Outlier Detection ($Z \ge 1.5$) & Hard Rejection.
  6. Trust-Weighted Robust Aggregation.
- **Optimizations Implemented:**
  - Automatic Mixed Precision (`torch.autocast("cuda")` + `GradScaler`).
  - GPU VRAM tensor preloading (PathMNIST uint8 tensors kept in GPU VRAM).
  - Parallel batch vectorization for prototype extraction and test evaluation.

---

## 3. Execution Verification & Benchmark Output
- **Runtime:** ~1.5 - 2.3 minutes on NVIDIA RTX 3050 Laptop GPU.
- **Client 8 Defense Isolation:** Client 8 trust drops below cluster mean and is actively isolated/rejected from aggregation with weight $0.0$.
- **Automated Summary Table:** Loads saved JSON records (`results/fedavg_labelflip_m0.1_final.json`, `results/fedpc_labelflip_m0.1.json`, `results/trustfedpc_labelflip_m0.1_v3.json`) for side-by-side viva comparison.
