# TrustFedPC

Byzantine-robust, prototype-based clustered federated learning for non-IID medical image classification (PathMNIST, ResNet-18).

TrustFedPC extends **FedPC** (Gao et al., IEEE JBHI 2025) by adding:
1. **Class-wise prototype verification** using penultimate-layer ResNet-18 embeddings (512-dim).
2. **Asymmetric EMA trust scoring** ($\alpha_{\text{down}} = 0.7$, $\alpha_{\text{up}} = 0.2$) for fast penalty and slow recovery.
3. **Dynamic cluster-wise Z-score anomaly rejection** ($Z \ge 1.5$) to isolate poisoned updates before aggregation.
4. **Trust-and-sample-weighted cluster FedAvg** with warm-start K-Means clustering ($K = 3$) and InfoNCE contrastive regularization ($\lambda = 0.5, \tau = 0.07$).

---

## Key Results Summary

Evaluated on PathMNIST (64×64, 9 classes, 10 Dirichlet non-IID clients with $\alpha = 0.5$). Full JSON logs and plots are included in [`results/`](results/).

| Attack Type & Fraction ($m$) | Plain FedAvg (20R) | Plain FedPC (10R / 20R) | TrustFedPC-Final (10R / 20R) | Gain vs. FedPC |
| :--- | :---: | :---: | :---: | :---: |
| **Clean ($m=0.0$)** | 86.82% | 79.02% / 86.81% | 72.93%* / **85.35%** | ~Parity |
| **Label-Flip ($m=0.1$)** | 84.65% | 71.60% / 80.00% | 59.93% (80.59% peak) / **83.98%** | **+3.98% (20R)** |
| **Label-Flip ($m=0.2$)** | 80.95% | 61.15% / 79.77% | 67.80% (72.96% peak) / **80.35%** | **+0.58% (20R)** |
| **Label-Flip ($m=0.3$)** | 87.90%† | 61.90% / 48.89% | 55.62% (73.66% peak) / **64.93%** | **+16.04% (20R)** |
| **Sign-Flip ($m=0.1$)** | N/A | 59.26% (10R) | 34.32% (70.84% peak) (10R) | +11.58% peak |
| **Sign-Flip ($m=0.2$)** | N/A | 38.26% (10R) | **62.83%** (10R) | **+24.57% (10R)** |
| **Sign-Flip ($m=0.3$)** | N/A | 18.64% (10R) | 18.64% (27.41% peak) (10R) | Collapse at 30% |

*\*Early exploratory Part A raw-trust baseline. †Highly oscillatory non-convergence (41.2%–87.9%).*

---

## Repository Structure

```text
TrustFedPC/
├── trustfedpc.py         # Main TrustFedPC-Final validation suite
├── fedpc.py              # FedPC baseline (prototype-clustered FL + InfoNCE)
├── fedavg.py             # Standard FedAvg baseline
├── demo.py               # Self-contained 5-round live defense demo
├── download_data.py      # Downloads PathMNIST (64x64) via MedMNIST
├── partition.py          # Creates Dirichlet non-IID client split (c=10, alpha=0.5)
├── plot_results.py       # Generates comparison plots from results/*.json
├── predict.py            # Runs sample test-image inference using saved weights
├── view_data.py          # Saves PathMNIST montage and prints class labels
├── run_remaining.ps1     # PowerShell batch runner for runs 10–18
├── data/                 # Client partition pickle & distribution plot
├── results/              # Experiment JSON logs & generated PNG plots
├── project_status/       # Full technical documentation & status logs
├── requirements.txt      # Frozen Python dependencies
└── .gitignore            # Excludes venv/, *.pth checkpoints, and caches
```

> **Note:** Large PyTorch checkpoint files (`results/*.pth`, ~427 MB total) and the local virtual environment (`venv/`, ~5.75 GB) are excluded via `.gitignore`. All experiment metric `.json` files and `.png` plots are included.

---

## Setup

```bash
python -m venv venv
# Windows PowerShell:
.\venv\Scripts\Activate.ps1
# Linux / macOS:
# source venv/bin/activate

pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cu118
```

*(If running on CPU only, install `torch` and `torchvision` without the `+cu118` suffix.)*

---

## Usage

1. **Download PathMNIST dataset:**
   ```bash
   python download_data.py
   ```
2. **Generate non-IID partition** (already included in `data/partition_c10_a0.5.pkl`):
   ```bash
   python partition.py
   ```
3. **Run the quick 5-round live demo:**
   ```bash
   python demo.py
   ```
4. **Run baselines or full TrustFedPC validation:**
   ```bash
   python fedavg.py
   python fedpc.py
   python trustfedpc.py --run_id 1
   ```
5. **Regenerate plots from `results/*.json`:**
   ```bash
   python plot_results.py
   ```

For the full technical specification, experimental methodology, and analysis, see [`project_status/PROJECT_STATUS-FINAL.md`](project_status/PROJECT_STATUS-FINAL.md).
