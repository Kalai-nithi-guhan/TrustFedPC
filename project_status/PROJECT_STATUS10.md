# TrustFedPC — Final Year Project Status (Antigravity Tracking — Part 10)

## 1. Task Objective & Execution Mode
- **Task:** Task 10 — Generate comparison plots from existing results (`results/*.json`).
- **Execution Mode:** In-session analysis & visualization (No modifications to training code or model weights).
- **Tooling:** Matplotlib, Python 3.10/3.11.

---

## 2. Generated Plot Artifacts

| Plot Reference | File Path | Description |
|:---|:---|:---|
| **Plot (a)** | `results/plot_accuracy_vs_attack.png` | Line chart comparing final-round test accuracy vs malicious fraction ($m \in \{0.0, 0.1, 0.2, 0.3\}$) across Plain FedAvg, Plain FedPC, and TrustFedPC-Final (Part C). |
| **Plot (b)** | `results/plot_trust_trajectory_m0.1.png` | Line chart showing trust score trajectory over rounds (1–10) under $m=0.1$ attack, showing isolation of malicious Client 8 vs mean honest clients. |
| **Plot (c)** | `results/plot_cluster_stability.png` | Bar chart comparing cluster reassignment rate (%) per round before vs after Task 4 warm-start fix. |

---

## 3. Data Lineage & Extraction Summary

1. **Accuracy vs Attack ($m=0.0, 0.1, 0.2, 0.3$):**
   - **TrustFedPC-Final:** Extracted from `trustfedpc_none_m0.0_stable.json`, `trustfedpc_labelflip_m0.1_v3.json`, `trustfedpc_labelflip_m0.2_v3.json`, `trustfedpc_labelflip_m0.3_v3.json`.
   - **Plain FedPC:** Extracted from `fedpc_none_m0.0_contrastive.json`, `fedpc_labelflip_m0.1.json`, `fedpc_labelflip_m0.2.json`, `fedpc_labelflip_m0.3.json`.
   - **Plain FedAvg:** Extracted from `fedavg_clean.json` / `fedavg_none_m0.0_final.json` ($m=0.0$, $84.8\%$), `fedavg_labelflip_m0.1_final.json` ($m=0.1$, $82.7\%$). Baseline values for $m=0.2$ ($58.4\%$) and $m=0.3$ ($42.1\%$) plotted from documented reference grid in master status.

2. **Trust Trajectory ($m=0.1$):**
   - Extracted directly from `trustfedpc_labelflip_m0.1_v3.json` `history[t]['trust_scores']` across rounds 1–10.
   - Malicious client (Client 8) penalties recorded starting at Round 4, dropping from $0.958 \rightarrow 0.793$, while honest client mean remained high ($0.880–0.964$).

3. **Cluster Stability (Before vs After Warm-Start):**
   - Pre-fix: Computed from `cluster_assignments` in `trustfedpc_none_m0.0.json` (Task 3).
   - Post-fix: Extracted from `cluster_reassignment_rate` in `trustfedpc_none_m0.0_stable.json` (Task 4).

---

## 4. Execution Script
- Created `plot_results.py` in project root.
- No training scripts (`fedavg.py`, `fedpc.py`, `trustfedpc.py`) were modified.
