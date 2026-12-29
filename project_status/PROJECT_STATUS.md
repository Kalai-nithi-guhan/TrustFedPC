Here's the full README content. Copy everything inside the code block below and save it as `PROJECT_STATUS.md` in `D:\FINAL-YR-PROJECT`. Paste this whole file into a new chat/account when you continue.

```markdown
# TrustFedPC — Final Year Project Status

## 1. Project Summary

**Base paper:** "FedPC: An Efficient Prototype-Based Clustered Federated Learning on
Medical Imaging" (Gao et al., IEEE JBHI, vol. 29, no. 10, Oct 2025).

**Proposed extension (this project):** TrustFedPC — adds a trust-aware security layer
to FedPC: dynamic client trust scoring, prototype verification, anomaly/malicious-client
detection, trust-aware client selection, and robust/secure aggregation.

**Research objective:** Determine whether adding trust-aware evaluation, prototype
verification, anomaly detection, and trust-aware aggregation to FedPC improves
robustness against malicious/poisoned clients while preserving FedPC's accuracy and
communication-efficiency benefits.

**Required comparison:** FedAvg vs FedPC vs TrustFedPC, with and without malicious
clients (0%, 10%, 20%, 30%), on accuracy/precision/recall/F1, communication cost, and
security metrics (detection rate, false-positive rate, robustness under attack).

Full original spec (all contributions, modules, architecture diagram, metrics) is
in the original project brief document — re-paste that if the new session needs it;
this file focuses on **implementation status**.

---

## 2. Hardware / Software Environment

- **GPU:** NVIDIA RTX 3050 (laptop)
- **OS:** Windows
- **Project folder:** `D:\FINAL-YR-PROJECT`
- **Python venv:** `D:\FINAL-YR-PROJECT\venv` (activate with
  `D:\FINAL-YR-PROJECT\venv\Scripts\activate`, shows as `(venv)` in prompt)
- **PyTorch:** `2.7.1+cu118` (GPU-enabled — confirmed working,
  `torch.cuda.is_available() == True`, device = `NVIDIA GeForce RTX 3050`)
  - Installed via:
    ```
    pip uninstall -y torch torchvision torchaudio
    pip install torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cu118
    ```
- **Other packages installed:** `medmnist`, `matplotlib`, `scikit-learn`
- **Not yet installed but will be needed:** none confirmed missing yet; may need
  `seaborn` or `pandas` later for result plots/tables — install with
  `pip install seaborn pandas` if used.

### Known environment gotchas (for the new session to know)
- Running Python code directly into `cmd.exe` fails with "not recognized" errors.
  All Python code must be saved into a `.py` file and run with `python file.py`.
- `notepad file.py` sometimes silently fails to save — always verify with
  `dir file.py` that the size is not 0 bytes before running.
- There were multiple old venvs on the machine with GPU-enabled PyTorch
  (`D:\projects\car_price\objectdetection`, `D:\projects\pdfreader`, both
  `2.7.1+cu118`) — not used for this project, just noted in case useful.

---

## 3. Dataset

- **Dataset:** MedMNIST — **PathMNIST** (colon pathology, 9 classes), image size 64×64.
- **Install:** `pip install medmnist`
- **Location on disk:** `C:\Users\Admin\.medmnist\pathmnist_64.npz` (default download
  location — NOT inside the project folder; scripts use default `root`, so don't move it).
- **Splits:** train = 89,996 images, val = 10,004, test = 7,180.
- **Classes (from `INFO["pathmnist"]["label"]`):** adipose, background, debris,
  lymphocytes, mucus, smooth muscle, normal colon mucosa, cancer-associated stroma,
  colorectal adenocarcinoma epithelium (verify exact order via `view_data.py` output).

### Non-IID client split (already done)
- `partition.py` creates a **Dirichlet-based non-IID split** into **10 clients**,
  α = 0.5, seed = 0.
- Saved to: `data/partition_c10_a0.5.pkl` (list of 10 numpy arrays of training-set
  indices, one array per client).
- Visualization saved to: `data/partition.png` (stacked bar chart of class counts
  per client).
- Client sizes obtained: `[12972, 9827, 12995, 5799, 5194, 12412, 3984, 8363, 7687, 10763]`
  — confirms strong non-IID skew (client sizes and class balance vary a lot).
- **Important:** FedAvg, FedPC, and TrustFedPC must all load this SAME pickle file
  so the comparison is fair. Do not regenerate the partition with a different seed
  between methods.

---

## 4. What Has Been Completed So Far

### ✅ Step 1 — Environment setup
GPU-enabled PyTorch confirmed working on the RTX 3050.

### ✅ Step 2 — Dataset download
PathMNIST downloaded and verified (89,996 / 10,004 / 7,180 samples, 64×64 images).

### ✅ Step 3 — Non-IID client partitioning
`partition.py` written and run successfully. Produces `data/partition_c10_a0.5.pkl`
and `data/partition.png`.

### ✅ Step 4 — FedAvg baseline implementation
`fedavg.py` written and working. It implements:
- ResNet-18 (`torchvision.models.resnet18(num_classes=9)`) as the local/global model.
- Local training per client (1 local epoch, batch size 64, SGD lr=0.01, mixed precision/AMP).
- Standard FedAvg aggregation (weighted average by client dataset size).
- Evaluation on the PathMNIST test set every round (accuracy, macro precision/recall/F1).
- **Attack injection support** (added, tested with `ATTACK="none"` so far):
  - `MAL_FRAC` — fraction of clients that are malicious (0.0 to 0.3).
  - `ATTACK` — `"none"`, `"labelflip"` (flips labels as `y = 8 - y` during local
    training), or `"signflip"` (reverses and scales the client's update by `SCALE`
    before sending it to the server — a model-poisoning attack).
  - Malicious client IDs are chosen randomly (seeded) and printed at the start of
    each run, e.g. `Malicious clients: [3, 7] | attack: signflip`.
- Saves per-run results to `results/fedavg_<attack>_m<frac>.json` (per-round acc/
  precision/recall/f1/comm_mb/seconds) and the trained model to
  `results/fedavg_<attack>_m<frac>.pth`.
- Communication cost tracked: ~44.7 MB per ResNet-18 model → **894.49 MB per round**
  for 10 clients (download + upload).

**Baseline result obtained (clean run, `MAL_FRAC=0.0`, `ATTACK="none"`, 20 rounds,
seed=0, fully reproducible — reran once and got identical numbers):**

| Metric (round 20) | Value |
|---|---|
| Accuracy | 86.82% |
| Precision (macro) | 82.78% |
| Recall (macro) | 82.96% |
| F1 (macro) | 82.33% |
| Time/round | ~28 s (first round ~36–42s due to GPU warmup) |
| Total time (20 rounds) | ~10 minutes |
| Comm cost/round | 894.49 MB |

Saved files: `results/fedavg_none_m0.0.json`, `results/fedavg_none_m0.0.pth`.

Accuracy is noisy round-to-round (ranges ~81–87% after round 9) due to non-IID
clients pulling the global model in different directions — this instability is
exactly the FedPC/TrustFedPC problem to solve. Not fully converged at 20 rounds;
final experiments should use 30–50 rounds and report mean of last 5 rounds across
3 seeds, not a single final round.

### ✅ Step 5 — Dataset viewing / prediction demo (in progress)
- `view_data.py` — saves a 10×10 montage image (`data/montage.png`) and prints
  class names. Written, not yet confirmed run.
- `predict.py` — loads a saved `.pth` model and shows true label / predicted label
  / confidence on 8 sample test images, saved to `results/predictions.png`.
  **Bug found and fix given:** script referenced old filename
  `results/fedavg_model.pth`; must be updated to
  `results/fedavg_none_m0.0.pth` to match the new per-run naming scheme.
  **Not yet confirmed working after the fix** — this is the next immediate action.

### ⏳ Step 6 — Attack experiments on FedAvg (NOT YET RUN)
Code is ready in `fedavg.py`. Still need to:
1. Set `MAL_FRAC=0.2`, `ATTACK="signflip"`, rerun, record results.
2. Set `MAL_FRAC=0.2`, `ATTACK="labelflip"`, rerun, record results.
3. Optionally sweep `MAL_FRAC` = 0.1, 0.2, 0.3 for both attacks.
This produces the "FedAvg is vulnerable" evidence the project needs.

---

## 5. Current Files in `D:\FINAL-YR-PROJECT`

```
D:\FINAL-YR-PROJECT\
├── venv\                                  (Python virtual environment, GPU torch)
├── data\
│   ├── partition_c10_a0.5.pkl             (10-client non-IID split, DONE)
│   ├── partition.png                      (visualization, DONE)
│   └── montage.png                        (dataset preview, if view_data.py was run)
├── results\
│   ├── fedavg_none_m0.0.json              (clean baseline metrics, DONE)
│   ├── fedavg_none_m0.0.pth               (clean trained model, DONE)
│   └── predictions.png                    (pending — fix predict.py path first)
├── partition.py                           (DONE, working)
├── fedavg.py                              (DONE, working, attack-capable)
├── view_data.py                           (written, not confirmed run)
└── predict.py                             (written, has a bug — fix filename, see below)
```

### Fix needed in `predict.py` (do this first in the new session)
Change:
```python
model.load_state_dict(torch.load("results/fedavg_model.pth", map_location="cpu"))
```
to:
```python
model.load_state_dict(torch.load("results/fedavg_none_m0.0.pth", map_location="cpu"))
```

---

## 6. What Is Left To Do (in order)

### A. Finish FedAvg attack experiments
- Run `fedavg.py` with `MAL_FRAC=0.2, ATTACK="signflip"` and `MAL_FRAC=0.2,
  ATTACK="labelflip"`. Confirm accuracy drops noticeably vs the 86.8% clean baseline.
  If it doesn't drop much, increase `SCALE` (currently 3.0) or `MAL_FRAC`.

### B. Implement FedPC (the base paper's method — required before TrustFedPC)
This is the biggest remaining piece. Needs:
1. **Prototype extraction module** — after local training, each client computes a
   class-wise mean feature vector (prototype) from its penultimate-layer features
   (before the final classification layer) for each class present in its data.
2. **Server-side clustering** — server collects all clients' prototypes, computes
   pairwise similarity (e.g. cosine distance between concatenated/averaged client
   prototype vectors), and runs K-means to group clients into clusters
   (paper's approach — check exact number of clusters used in the paper if possible).
3. **Cluster-wise aggregation** — instead of one global model, maintain one model
   per cluster; aggregate (FedAvg-style) only within each cluster.
4. **Dual-prototype strategy** — the paper uses two types of prototypes (check paper
   for exact definition — likely a local prototype and a global/cluster prototype);
   implement both if the paper's details are available, else document as a
   simplification.
5. **Prototype-contrastive learning** — add a contrastive loss term during local
   training that pulls a client's features toward its own class prototype and
   pushes away from other classes' prototypes (e.g. InfoNCE-style loss using
   prototypes as the "positive"/"negative" anchors).
6. Save results the same way as FedAvg: `results/fedpc_<attack>_m<frac>.json`.

**Suggested implementation order:** start with prototype extraction + K-means
clustering + cluster-wise aggregation only (this alone demonstrates the core idea).
Add prototype-contrastive loss after that works, since it's the most complex piece
and not strictly required to show the clustering benefit.

### C. Implement TrustFedPC (this project's actual contribution)
Built on top of the working FedPC code:
1. **Prototype verification module** — cosine similarity between a client's current
   round prototype and (a) its own previous-round prototype, (b) its cluster's
   prototype. Flag large drops in similarity as anomalous.
2. **Trust scoring module** — combine into one normalized [0,1] score per client:
   - Prototype consistency (from step 1)
   - Update consistency (cosine similarity of client's model update vs. cluster's
     median update)
   - Optional: small server-side validation set accuracy per client update
   - Historical trust via exponential moving average:
     `T_t = β·T_(t-1) + (1-β)·current_score`
   - Use a warm-up period (e.g. first 3 rounds get equal/neutral trust — no history
     exists yet).
3. **Anomaly/malicious detection module** — threshold or statistical method
   (robust z-score using median/MAD, or Isolation Forest) on the trust-related
   features to flag likely-malicious clients.
4. **Trust-aware selection/weighting** — reject clients below a trust threshold τ,
   and/or use trust score as the aggregation weight instead of (or combined with)
   dataset size.
5. **Robust/secure aggregation** — inside each cluster, use trust-weighted averaging
   combined with norm-clipping or trimmed-mean/median instead of plain averaging.
6. **Critical design notes (from earlier planning):**
   - Compare each client against its own history/cluster, NOT the global population
     average — otherwise honest non-IID clients get false-flagged.
   - Verify prototypes and compute trust BEFORE clustering, so a malicious client
     can't corrupt the clustering step itself.
   - Keep "client trust scoring" and "aggregation robustness" as clearly separate
     code modules/sections in the report — the brief explicitly requires this
     distinction.
7. Save results: `results/trustfedpc_<attack>_m<frac>.json`, plus trust-score logs
   per client per round (needed for the "trust score evolution" plot).

### D. Full experiment grid
Run FedAvg, FedPC, TrustFedPC × malicious fraction {0%, 10%, 20%, 30%} × attack type
{signflip, labelflip} × (ideally) 3 seeds. Use 30–50 rounds per run once the pipeline
is trusted (fewer rounds like 15–20 are fine while debugging).
Time budget estimate: each run ~10–20 min on the 3050 (FedPC/TrustFedPC likely
1.3–1.5× slower than FedAvg due to prototype/trust computation) → full grid feasible
in a few overnight sessions.

### E. Evaluation & metrics collection
- Model performance: accuracy, precision, recall, F1 (already computed per round).
- FL performance: communication cost (already computed), rounds to convergence,
  training time.
- Security performance: malicious-client detection rate (TPR), false-positive rate,
  detection precision/recall, accuracy under increasing malicious %.
- Build comparison tables and plots:
  - Accuracy vs. rounds (per method)
  - Accuracy vs. malicious % (per method)
  - Trust-score evolution over rounds, honest vs malicious clients (TrustFedPC only)
  - Communication cost & training time comparison

### F. Report + demo
- Write up methodology, architecture diagram (already specified in original brief),
  results tables/plots, and honest discussion of limitations (this is a simulation,
  not a real multi-institution deployment; "secure aggregation" = robust aggregation,
  not cryptographic security — state this explicitly).
- Optional: small Streamlit/Gradio dashboard showing prediction demo + per-client
  trust scores per round for the final presentation.

---

## 7. Key Numbers To Remember

- Non-IID split: 10 clients, Dirichlet α = 0.5, seed 0, saved in
  `data/partition_c10_a0.5.pkl` — reuse for every method.
- Model: ResNet-18, 9-class output, ~44.7 MB per model (~11.17M float32 params).
- FedAvg clean baseline (20 rounds): **86.82% acc / 82.33% F1**, 894.49 MB/round comm,
  ~28s/round on the RTX 3050.
- Malicious client ratios to test: 0%, 10%, 20%, 30%.
- Attack types implemented: `labelflip` (data poisoning), `signflip` (model
  poisoning, scale factor 3.0, configurable).

---

## 8. How To Resume In A New Session

1. Paste this whole file to the new Claude session/account.
2. Also paste the original project brief document (the full FedPC/TrustFedPC spec
   with all contributions, modules, architecture diagram) if it's not already
   available, since this README summarizes but doesn't fully replace it.
3. Say something like: "I'm continuing my TrustFedPC final year project. Here's my
   status file. FedAvg baseline is done and working on an RTX 3050 laptop GPU.
   Next I need to implement FedPC (prototype extraction, K-means clustering,
   cluster-wise aggregation) — please write that code next, following the same
   style as my existing `fedavg.py`."
4. Share `fedavg.py` and `partition.py` contents too if asked, or say they're
   available and describe their structure (as in Section 4/5 above) so the new
   session can extend them consistently rather than rewriting from scratch.
```

A few notes before you switch accounts: fix the `predict.py` filename first (one line, given above) so you have a working demo, and run the sign-flip attack experiment if you have time before switching, since that result is quick to get and valuable to carry over. Good luck with the FedPC implementation — paste this file back to me any time if you return to this account.