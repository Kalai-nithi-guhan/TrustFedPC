"""
================================================================================
TrustFedPC Live Demonstration Script
================================================================================
A fast, self-contained demonstration of TrustFedPC-Final (5 Rounds).
Simulates a real-world decentralized hospital network (PathMNIST, 10 clients)
under an active data-poisoning attack (Label-Flipping).

Demonstrates:
  1. Class-wise Feature Prototype Extraction (ResNet-18)
  2. Prototype-Contrastive Loss (InfoNCE)
  3. Dynamic Asymmetric EMA Trust Scoring
  4. Dynamic Cluster-Wise Z-Score Anomaly Isolation
  5. Trust-Weighted Robust Aggregation
================================================================================
"""

import os
import sys
import time
import json
import pickle
import numpy as np
import torch
import torch.nn as nn
import torchvision
from medmnist import PathMNIST
from sklearn.cluster import KMeans
from sklearn.metrics import accuracy_score, precision_recall_fscore_support

if hasattr(sys.stdout, 'reconfigure'):
    try:
        sys.stdout.reconfigure(encoding='utf-8')
    except Exception:
        pass

# --- Hyperparameters & Configuration ---
NUM_CLIENTS = 10
ALPHA = 0.5
NUM_CLUSTERS = 3
LAMBDA_CONTRASTIVE = 0.5
TEMPERATURE = 0.07
EMA_ALPHA_DOWN = 0.7
EMA_ALPHA_UP = 0.2
Z_THRESHOLD = 1.5
ROUNDS = 5
LOCAL_EPOCHS = 1
BS = 64
LR = 0.01
SEED = 0

# Configurable Malicious Client Selection
MALICIOUS_CLIENTS = {4}

# Dynamic attack scenario description
mal_pct = (len(MALICIOUS_CLIENTS) / NUM_CLIENTS) * 100
mal_clients_str = ", ".join(str(c) for c in sorted(MALICIOUS_CLIENTS)) if MALICIOUS_CLIENTS else "None"
mal_desc = f"Client {mal_clients_str}" if len(MALICIOUS_CLIENTS) == 1 else f"Clients [{mal_clients_str}]"

print("\n" + "=" * 80)
print("  TRUSTFEDPC: LIVE SECURITY & ROBUSTNESS DEMONSTRATION")
print("  Autonomous Defense Against Data Poisoning in Clustered Federated Learning")
print("=" * 80)

# Set random seeds
torch.manual_seed(SEED)
np.random.seed(SEED)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
use_amp = device.type == "cuda"
gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
print(f"[*] Compute Device     : {gpu_name} (AMP: {use_amp})")
print(f"[*] Total Clients      : {NUM_CLIENTS} non-IID nodes (Dirichlet alpha={ALPHA})")
print(f"[*] Attack Scenario    : {mal_pct:.0f}% Malicious Node(s) ({mal_desc}: Label-Flipping)")
print(f"[*] Total Demo Rounds  : {ROUNDS}")
print("-" * 80)

print("[+] Preloading PathMNIST (64x64) into GPU Memory...")
def load_data(split):
    ds = PathMNIST(split=split, download=False, size=64)
    X = torch.from_numpy(ds.imgs).permute(0, 3, 1, 2).contiguous()
    Y = torch.from_numpy(ds.labels.squeeze()).long()
    return X, Y

Xtr_raw, Ytr_raw = load_data("train")
Xte_raw, Yte_raw = load_data("test")

Xtr_dev = Xtr_raw.to(device)
Ytr_dev = Ytr_raw.to(device)
Xte_dev = Xte_raw.to(device)
Yte_cpu = Yte_raw.numpy()

partition_file = f"data/partition_c{NUM_CLIENTS}_a{ALPHA}.pkl"
if not os.path.exists(partition_file):
    print(f"[!] Error: Partition file {partition_file} not found.")
    sys.exit(1)

with open(partition_file, "rb") as f:
    parts = [torch.from_numpy(p).to(device) for p in pickle.load(f)]
sizes = [len(p) for p in parts]
total_data_size = sum(sizes)

def prep_batch(xb):
    return (xb.float() / 255.0 - 0.5) / 0.5

# 2. ResNet-18 Feature Extractor Model
class ResNet18FedPC(torchvision.models.ResNet):
    def __init__(self, num_classes=9):
        super().__init__(torchvision.models.resnet.BasicBlock, [2, 2, 2, 2], num_classes=num_classes)

    def forward(self, x, return_feat=False):
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.maxpool(x)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)
        x = self.avgpool(x)
        feat = torch.flatten(x, 1)
        out = self.fc(feat)
        if return_feat:
            return out, feat
        return out

def make_model():
    return ResNet18FedPC(num_classes=9).to(device)

def local_train(model, idx, own_protos=None, cluster_neg_protos=None, flip=False):
    model.train()
    opt = torch.optim.SGD(model.parameters(), lr=LR, momentum=0.9)
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    loss_fn = nn.CrossEntropyLoss()
    
    total_con_loss = 0.0
    con_batches = 0
    
    own_protos_norm = {}
    if own_protos is not None:
        for c_id, p in own_protos.items():
            p_dev = p.to(device).float()
            own_protos_norm[c_id] = nn.functional.normalize(p_dev, p=2, dim=0)
            
    cluster_negs_norm = {}
    if cluster_neg_protos is not None:
        for c_id, negs in cluster_neg_protos.items():
            if negs is not None and len(negs) > 0:
                negs_dev = negs.to(device).float()
                cluster_negs_norm[c_id] = nn.functional.normalize(negs_dev, p=2, dim=1)
    
    BS_TRAIN = BS
    for _ in range(LOCAL_EPOCHS):
        perm = idx[torch.randperm(len(idx), device=device)]
        for i in range(0, len(perm), BS_TRAIN):
            b = perm[i:i + BS_TRAIN]
            if len(b) < 2:
                continue
            x, y = prep_batch(Xtr_dev[b]), Ytr_dev[b]
            if flip:
                y = 8 - y
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, enabled=use_amp):
                out, feat = model(x, return_feat=True)
                loss_ce = loss_fn(out, y)
                
                if own_protos_norm and cluster_negs_norm:
                    feat_norm = nn.functional.normalize(feat.float(), p=2, dim=1)
                    class_con_losses = []
                    for c_cls in torch.unique(y).tolist():
                        if c_cls in own_protos_norm and c_cls in cluster_negs_norm:
                            mask = (y == c_cls)
                            z_c = feat_norm[mask]
                            p_pos = own_protos_norm[c_cls].unsqueeze(0)
                            p_negs = cluster_negs_norm[c_cls]
                            
                            pos_sim = torch.sum(z_c * p_pos, dim=1, keepdim=True) / TEMPERATURE
                            neg_sim = torch.matmul(z_c, p_negs.T) / TEMPERATURE
                            logits = torch.cat([pos_sim, neg_sim], dim=1)
                            loss_c = -torch.log_softmax(logits, dim=1)[:, 0].mean()
                            class_con_losses.append(loss_c)
                            
                    if class_con_losses:
                        loss_con = torch.stack(class_con_losses).mean()
                        loss = loss_ce + LAMBDA_CONTRASTIVE * loss_con
                        total_con_loss += loss_con.item()
                        con_batches += 1
                    else:
                        loss = loss_ce
                else:
                    loss = loss_ce
                    
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            
    avg_con = (total_con_loss / con_batches) if con_batches > 0 else 0.0
    return avg_con

@torch.no_grad()
def extract_prototypes(model, idx):
    model.eval()
    feats_by_class = {c: [] for c in range(9)}
    BS_PROTO = 1024
    MAX_PROTO_SAMPLES = 2048
    if len(idx) > MAX_PROTO_SAMPLES:
        perm = torch.randperm(len(idx), device=device)
        eval_idx = idx[perm[:MAX_PROTO_SAMPLES]]
    else:
        eval_idx = idx
    for i in range(0, len(eval_idx), BS_PROTO):
        b = eval_idx[i:i + BS_PROTO]
        x, y = prep_batch(Xtr_dev[b]), Ytr_dev[b]
        with torch.autocast(device_type=device.type, enabled=use_amp):
            _, feat = model(x, return_feat=True)
        feat_cpu = feat.float().cpu()
        y_cpu = y.cpu()
        for c in range(9):
            mask = (y_cpu == c)
            if mask.any():
                feats_by_class[c].append(feat_cpu[mask])
    protos = {}
    for c in range(9):
        if feats_by_class[c]:
            protos[c] = torch.cat(feats_by_class[c], dim=0).mean(dim=0)
    return protos

def compute_raw_trust_scores(client_prototypes, client_assignments):
    raw_trust_scores = [1.0] * NUM_CLIENTS
    has_collapse = False
    
    for k in range(NUM_CLUSTERS):
        members = [c for c in range(NUM_CLIENTS) if client_assignments[c] == k]
        if len(members) <= 1:
            if len(members) == 1:
                has_collapse = True
                raw_trust_scores[members[0]] = 1.0
            continue
            
        cluster_centroids = {}
        for c_id in range(9):
            class_protos = [client_prototypes[m][c_id] for m in members if c_id in client_prototypes[m]]
            if class_protos:
                cluster_centroids[c_id] = torch.stack(class_protos).mean(dim=0)
                
        for m in members:
            sims = []
            for c_id, p in client_prototypes[m].items():
                if c_id in cluster_centroids:
                    p_norm = nn.functional.normalize(p.float(), p=2, dim=0)
                    c_norm = nn.functional.normalize(cluster_centroids[c_id].float(), p=2, dim=0)
                    sim = torch.dot(p_norm, c_norm).item()
                    sims.append(sim)
            if sims:
                avg_sim = float(np.mean(sims))
                t_score = max(0.0, min(1.0, (avg_sim + 1.0) / 2.0))
                raw_trust_scores[m] = t_score
            else:
                raw_trust_scores[m] = 1.0
                
    return raw_trust_scores, has_collapse

def fedavg_agg(states, weights):
    w = torch.tensor(weights, dtype=torch.float32)
    w_sum = w.sum()
    if w_sum <= 0:
        return states[0]
    w = w / w_sum
    out = {}
    for k in states[0]:
        if states[0][k].is_floating_point():
            out[k] = sum(wi * s[k] for wi, s in zip(w, states))
        else:
            out[k] = states[0][k].clone()
    return out

@torch.no_grad()
def evaluate(model):
    model.eval()
    preds = []
    BS_EVAL = 1024
    for i in range(0, len(Xte_dev), BS_EVAL):
        b_x = prep_batch(Xte_dev[i:i + BS_EVAL])
        with torch.autocast(device_type=device.type, enabled=use_amp):
            preds.append(model(b_x).argmax(1).cpu())
    p = torch.cat(preds).numpy()
    pr, rc, f1, _ = precision_recall_fscore_support(Yte_cpu, p, average="macro", zero_division=0)
    return accuracy_score(Yte_cpu, p), pr, rc, f1

# 3. Main Live Demo Execution Loop
start_total_time = time.time()

base_init = make_model().state_dict()
cluster_models = [make_model() for _ in range(NUM_CLUSTERS)]
for m in cluster_models:
    m.load_state_dict(base_init)

client_model = make_model()
client_assignments = [c % NUM_CLUSTERS for c in range(NUM_CLIENTS)]
prev_assignments_for_churn = list(client_assignments)
prev_client_prototypes = None
prev_client_assignments = None
prev_centroids = None
prev_smooth_trust = None

total_rejections_mal = 0
final_acc = 0.0
final_f1 = 0.0

print("\n[*] Starting 5-Round Federated Convergence & Defense Loop...\n")

for r in range(1, ROUNDS + 1):
    t0 = time.time()
    cstates = [{k: v.detach().clone() for k, v in m.state_dict().items()} for m in cluster_models]
    
    client_states = []
    client_prototypes = []
    client_con_losses = []
    
    # --- A. Local Client Training & Prototype Extraction ---
    for c in range(NUM_CLIENTS):
        k = client_assignments[c]
        client_model.load_state_dict(cstates[k])
        is_mal = c in MALICIOUS_CLIENTS
        
        own_protos = None
        cluster_neg_protos = None
        if prev_client_prototypes is not None and prev_client_assignments is not None:
            own_protos = prev_client_prototypes[c]
            k_prev = prev_client_assignments[c]
            cluster_members = [m for m in range(NUM_CLIENTS) if prev_client_assignments[m] == k_prev]
            cluster_neg_protos = {}
            for y_class in range(9):
                negs_list = []
                for m in cluster_members:
                    for cls_id, proto in prev_client_prototypes[m].items():
                        if cls_id != y_class:
                            negs_list.append(proto)
                if len(negs_list) == 0:
                    for m_all in range(NUM_CLIENTS):
                        for cls_id, proto in prev_client_prototypes[m_all].items():
                            if cls_id != y_class:
                                negs_list.append(proto)
                cluster_neg_protos[y_class] = torch.stack(negs_list) if negs_list else None
                
        con_loss = local_train(
            client_model, parts[c],
            own_protos=own_protos, cluster_neg_protos=cluster_neg_protos,
            flip=is_mal
        )
        client_con_losses.append(con_loss)
        st = {k_param: v.detach().cpu().clone() for k_param, v in client_model.state_dict().items()}
        client_states.append(st)
        protos = extract_prototypes(client_model, parts[c])
        client_prototypes.append(protos)
        
    prev_client_prototypes = client_prototypes
    prev_client_assignments = list(client_assignments)
    
    # --- B. Server-Side Prototype Clustering ---
    summary_vectors = []
    for c in range(NUM_CLIENTS):
        vec = np.zeros(9 * 512, dtype=np.float32)
        for class_id, p in client_prototypes[c].items():
            vec[class_id * 512 : (class_id + 1) * 512] = p.numpy()
        summary_vectors.append(vec)
    summary_vectors = np.stack(summary_vectors, axis=0)
    
    if prev_centroids is not None:
        kmeans = KMeans(n_clusters=NUM_CLUSTERS, init=prev_centroids, n_init=1, random_state=SEED + r)
    else:
        kmeans = KMeans(n_clusters=NUM_CLUSTERS, init='k-means++', n_init=10, random_state=SEED + r)
        
    new_assignments = kmeans.fit_predict(summary_vectors).tolist()
    prev_centroids = kmeans.cluster_centers_
    churn = sum(1 for c in range(NUM_CLIENTS) if new_assignments[c] != prev_assignments_for_churn[c]) / NUM_CLIENTS
    prev_assignments_for_churn = list(new_assignments)
    client_assignments = new_assignments
    
    # --- C. Trust Scoring & Outlier Detection ---
    raw_trust_scores, has_collapse = compute_raw_trust_scores(client_prototypes, client_assignments)
    if prev_smooth_trust is None:
        smooth_trust_scores = list(raw_trust_scores)
    else:
        smooth_trust_scores = []
        for raw_t, prev_t in zip(raw_trust_scores, prev_smooth_trust):
            alpha_ema = EMA_ALPHA_DOWN if raw_t < prev_t else EMA_ALPHA_UP
            smooth_t = alpha_ema * raw_t + (1.0 - alpha_ema) * prev_t
            smooth_trust_scores.append(smooth_t)
    prev_smooth_trust = list(smooth_trust_scores)
    
    rejected_clients = []
    for k in range(NUM_CLUSTERS):
        members = [c for c in range(NUM_CLIENTS) if client_assignments[c] == k]
        if len(members) >= 2:
            m_trusts = [smooth_trust_scores[c] for c in members]
            mu_k = float(np.mean(m_trusts))
            sigma_k = float(np.std(m_trusts))
            if sigma_k > 1e-6:
                threshold_k = mu_k - Z_THRESHOLD * sigma_k
                for c in members:
                    if smooth_trust_scores[c] < threshold_k:
                        rejected_clients.append(c)
                        
    # --- D. Trust-Weighted Robust Aggregation ---
    cluster_sizes = [0] * NUM_CLUSTERS
    for k in range(NUM_CLUSTERS):
        members = [c for c in range(NUM_CLIENTS) if client_assignments[c] == k]
        if members:
            eff_weights = []
            for c in members:
                if c in rejected_clients:
                    eff_weights.append(0.0)
                else:
                    eff_weights.append(sizes[c] * smooth_trust_scores[c])
            sum_w = sum(eff_weights)
            cluster_sizes[k] = sum([sizes[c] for c in members])
            if sum_w > 0:
                new_st = fedavg_agg([client_states[c] for c in members], eff_weights)
                cluster_models[k].load_state_dict(new_st)
        else:
            cluster_sizes[k] = 0
            
    # --- E. Evaluation & Metrics ---
    overall_acc, overall_pr, overall_rc, overall_f1 = 0.0, 0.0, 0.0, 0.0
    for k in range(NUM_CLUSTERS):
        c_acc, c_pr, c_rc, c_f1 = evaluate(cluster_models[k])
        weight = cluster_sizes[k] / total_data_size
        overall_acc += weight * c_acc
        overall_pr += weight * c_pr
        overall_rc += weight * c_rc
        overall_f1 += weight * c_f1
        
    round_time = time.time() - t0
    final_acc = overall_acc
    final_f1 = overall_f1
    
    # Calculate Honest vs Malicious Metrics
    honest_trusts = [smooth_trust_scores[c] for c in range(NUM_CLIENTS) if c not in MALICIOUS_CLIENTS]
    mean_honest_trust = float(np.mean(honest_trusts)) if honest_trusts else 1.0
    
    if len(MALICIOUS_CLIENTS) == 1:
        mal_id = next(iter(MALICIOUS_CLIENTS))
        mal_trust_val = smooth_trust_scores[mal_id]
        mal_is_rej = (mal_id in rejected_clients)
        if mal_is_rej:
            total_rejections_mal += 1
        status_tag = "[!] FLAGGED (Below Cluster Mean)" if (mal_trust_val < mean_honest_trust) else "[OK] Normal"
        defense_tag = f"[BLOCKED] Client {mal_id} REJECTED (Weight = 0.0)" if mal_is_rej else f"[MONITORED] Client {mal_id} Downweighted"
        mal_trust_line = f"                           : Malicious Client {mal_id} Trust = {mal_trust_val:.4f} {status_tag}"
    else:
        mal_trusts = [smooth_trust_scores[c] for c in sorted(MALICIOUS_CLIENTS)]
        mean_mal_trust = float(np.mean(mal_trusts)) if mal_trusts else 1.0
        mal_rejected_count = sum(1 for c in MALICIOUS_CLIENTS if c in rejected_clients)
        if mal_rejected_count > 0:
            total_rejections_mal += 1
        status_tag = "[!] FLAGGED" if (mean_mal_trust < mean_honest_trust) else "[OK] Normal"
        defense_tag = f"[BLOCKED] {mal_rejected_count}/{len(MALICIOUS_CLIENTS)} Malicious Clients REJECTED" if mal_rejected_count > 0 else f"[MONITORED] Malicious Clients Downweighted"
        mal_trust_vals_str = ", ".join(f"C{c}: {smooth_trust_scores[c]:.4f}" for c in sorted(MALICIOUS_CLIENTS))
        mal_trust_line = f"                           : Malicious Clients Trust = [{mal_trust_vals_str}] {status_tag}"
    
    print(f"================================================================================")
    print(f" >>> FEDERATED ROUND {r}/{ROUNDS} | Elapsed: {round_time:.1f}s")
    print(f"--------------------------------------------------------------------------------")
    print(f"  * Clusters (K={NUM_CLUSTERS})    : Churn Rate = {churn*100:.0f}% | Active Distributions: {dict(enumerate(client_assignments))}")
    print(f"  * Prototype Verification : Honest Nodes Mean Trust = {mean_honest_trust:.4f}")
    print(mal_trust_line)
    print(f"  * Defense Action Taken   : {defense_tag}")
    print(f"  * Global Performance     : Test Accuracy = {overall_acc*100:.2f}% | Macro F1 = {overall_f1*100:.2f}%")
    print(f"================================================================================\n")

total_runtime = time.time() - start_total_time

# 4. Read Saved Baseline Data from JSON files for exact side-by-side comparison
def load_saved_acc(filepath, target_round=5):
    if not os.path.exists(filepath):
        return None
    with open(filepath, "r") as f:
        d = json.load(f)
    if isinstance(d, list):
        for item in d:
            if item.get("round") == target_round:
                return item["acc"]
        return d[-1]["acc"]
    if isinstance(d, dict) and "history" in d:
        for item in d["history"]:
            if item.get("round") == target_round:
                return item["acc"]
        return d["history"][-1]["acc"]
    return None

saved_fedavg_r5 = load_saved_acc("results/fedavg_labelflip_m0.1_final.json", 5)
saved_fedpc_r5 = load_saved_acc("results/fedpc_labelflip_m0.1.json", 5)
saved_trustfedpc_r5 = load_saved_acc("results/trustfedpc_labelflip_m0.1_v3.json", 5)

# 5. Final Presentation Summary
print("\n" + "#" * 80)
print("  LIVE DEMO EXECUTION SUMMARY")
print("#" * 80)
print(f"  Total Runtime               : {total_runtime:.2f} seconds (Target: < 90s)")
print(f"  Live Run Final Accuracy     : {final_acc*100:.2f}% (Macro F1: {final_f1*100:.2f}%)")
if len(MALICIOUS_CLIENTS) == 1:
    mal_id = next(iter(MALICIOUS_CLIENTS))
    print(f"  Malicious Client Rejections : Client {mal_id} caught/rejected in {total_rejections_mal}/{ROUNDS} rounds")
else:
    print(f"  Malicious Client Rejections : Malicious nodes ({mal_clients_str}) caught/rejected in {total_rejections_mal}/{ROUNDS} rounds")
print("-" * 80)
print(f"  SIDE-BY-SIDE BENCHMARK COMPARISON (Under {mal_pct:.0f}% Label-Flipping Attack)")
print("-" * 80)
print(f"  {'Method / Architecture':<35} | {'Round 5 Acc':<14} | {'Status / Defense'}")
print(f"  {'-'*35}-|-{'-'*14}-|-{'-'*25}")
if saved_fedavg_r5 is not None:
    print(f"  {'Plain FedAvg (Saved JSON)':<35} | {saved_fedavg_r5*100:.2f}%{' '*7} | No Defense (Vulnerable)")
if saved_fedpc_r5 is not None:
    print(f"  {'Plain FedPC (Saved JSON)':<35} | {saved_fedpc_r5*100:.2f}%{' '*7} | Passive Clustering Only")
if saved_trustfedpc_r5 is not None:
    print(f"  {'TrustFedPC-Final (Saved JSON)':<35} | {saved_trustfedpc_r5*100:.2f}%{' '*7} | Multi-Tier Defense Active")
print(f"  {'TrustFedPC-Final (LIVE RUN)':<35} | {final_acc*100:.2f}%{' '*7} | Multi-Tier Defense Active")
print("-" * 80)
if saved_fedpc_r5 is not None:
    gain = (final_acc - saved_fedpc_r5) * 100
    print(f"  >>> Defense Robustness Advantage: +{gain:.2f}% over Plain FedPC at Round 5.")
print("#" * 80 + "\n")