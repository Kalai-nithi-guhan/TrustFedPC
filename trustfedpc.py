# ==============================================================================
# TrustFedPC-Final — frozen configuration, do not modify further
# Full-Scale Validation Suite (Task 8 & Task 9)
#
# Freezes Task 7 Part C architecture as the definitive TrustFedPC configuration:
#  - Penultimate-Layer Feature Extraction (ResNet-18)
#  - Prototype-Contrastive InfoNCE Loss (Lambda=0.5, Temp=0.07)
#  - Warm-Start K-Means Clustering (K=3)
#  - Asymmetric EMA Trust Smoothing (alpha_down=0.7, alpha_up=0.2)
#  - Dynamic Cluster-wise Z-Score Outlier Rejection (Z=1.5)
#  - Trust-Weighted Cluster-wise FedAvg Aggregation
# ==============================================================================

import json, os, pickle, time, sys, gc
import numpy as np
import torch, torch.nn as nn
import torchvision
from medmnist import PathMNIST
from sklearn.cluster import KMeans
from sklearn.metrics import accuracy_score, precision_recall_fscore_support

NUM_CLIENTS, ALPHA = 10, 0.5
NUM_CLUSTERS = 3
LAMBDA_CONTRASTIVE = 0.5
TEMPERATURE = 0.07
EMA_ALPHA_DOWN = 0.7
EMA_ALPHA_UP = 0.2
Z_THRESHOLD = 1.5
ROUNDS_DEFAULT = 20
LOCAL_EPOCHS, BS, LR = 1, 64, 0.01
SEED = 0
SIGN_FLIP_SCALE = -1.0

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
use_amp = device.type == "cuda"
print("Device:", device)
torch.manual_seed(SEED); np.random.seed(SEED)

def load(split):
    ds = PathMNIST(split=split, download=False, size=64)
    X = torch.from_numpy(ds.imgs).permute(0, 3, 1, 2).contiguous()   # uint8
    Y = torch.from_numpy(ds.labels.squeeze()).long()
    return X, Y

Xtr, Ytr = load("train")
Xte, Yte = load("test")

with open(f"data/partition_c{NUM_CLIENTS}_a{ALPHA}.pkl", "rb") as f:
    parts = [torch.from_numpy(p) for p in pickle.load(f)]
sizes = [len(p) for p in parts]
total_data_size = sum(sizes)

def prep(xb):
    return (xb.to(device, non_blocking=True).float() / 255.0 - 0.5) / 0.5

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
    
    for _ in range(LOCAL_EPOCHS):
        perm = idx[torch.randperm(len(idx))]
        for i in range(0, len(perm), BS):
            b = perm[i:i + BS]
            if len(b) < 2:
                continue
            x, y = prep(Xtr[b]), Ytr[b].to(device)
            if flip:
                y = 8 - y
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, enabled=use_amp):
                out, feat = model(x, return_feat=True)
                loss_ce = loss_fn(out, y)
                
                # InfoNCE prototype-contrastive loss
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
            scaler.step(opt); scaler.update()
            
    avg_con = (total_con_loss / con_batches) if con_batches > 0 else 0.0
    return avg_con

@torch.no_grad()
def extract_prototypes(model, idx):
    model.eval()
    feats_by_class = {c: [] for c in range(9)}
    for i in range(0, len(idx), 256):
        b = idx[i:i + 256]
        x, y = prep(Xtr[b]), Ytr[b]
        with torch.autocast(device_type=device.type, enabled=use_amp):
            _, feat = model(x, return_feat=True)
        feat_cpu = feat.float().cpu()
        for c in range(9):
            mask = (y == c)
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

def fedavg(states, weights):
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
    for i in range(0, len(Xte), 512):
        with torch.autocast(device_type=device.type, enabled=use_amp):
            preds.append(model(prep(Xte[i:i + 512])).argmax(1).cpu())
    p, y = torch.cat(preds).numpy(), Yte.numpy()
    pr, rc, f1, _ = precision_recall_fscore_support(y, p, average="macro", zero_division=0)
    return accuracy_score(y, p), pr, rc, f1

# ==============================================================================
# 1. FedAvg Run
# ==============================================================================
def run_fedavg(mal_frac=0.0, attack="none", rounds=ROUNDS_DEFAULT, save_name=""):
    print(f"\n=======================================================")
    print(f"RUNNING FEDAVG (ROUNDS={rounds}): attack={attack}, mal_frac={mal_frac}")
    print(f"Output: results/{save_name}.json")
    print(f"=======================================================")
    torch.manual_seed(SEED); np.random.seed(SEED)
    num_mal = int(round(mal_frac * NUM_CLIENTS)) if attack != "none" else 0
    mal_set = set(np.random.default_rng(SEED).choice(NUM_CLIENTS, num_mal, replace=False).tolist())
    print("Malicious clients:", sorted(mal_set), "| attack:", attack)

    global_model = make_model()
    client_model = make_model()
    model_mb = sum(p.numel() for p in global_model.parameters()) * 4 / 1e6
    history = []

    for r in range(1, rounds + 1):
        t0 = time.time()
        gstate = {k: v.detach().clone() for k, v in global_model.state_dict().items()}
        states = []
        for c in range(NUM_CLIENTS):
            client_model.load_state_dict(gstate)
            is_mal = c in mal_set
            local_train(client_model, parts[c], flip=(is_mal and attack == "labelflip"))
            
            # Sign-flip attack handling
            if is_mal and attack == "signflip":
                st = {}
                for k_param, v in client_model.state_dict().items():
                    if v.is_floating_point():
                        init_v = gstate[k_param].cpu()
                        st[k_param] = init_v + SIGN_FLIP_SCALE * (v.cpu() - init_v)
                    else:
                        st[k_param] = v.detach().cpu().clone()
            else:
                st = {k: v.detach().cpu().clone() for k, v in client_model.state_dict().items()}
            states.append(st)
            
        global_model.load_state_dict(fedavg(states, sizes))
        acc, pr, rc, f1 = evaluate(global_model)
        comm = 2 * NUM_CLIENTS * model_mb
        round_log = dict(
            round=r, acc=acc, precision=pr, recall=rc, f1=f1,
            comm_mb=comm, seconds=time.time() - t0
        )
        history.append(round_log)
        print(f"FedAvg Round {r:2d} | acc {acc:.4f} | P {pr:.4f} | R {rc:.4f} | F1 {f1:.4f} | {time.time() - t0:.0f}s")

    best_r_idx = int(np.argmax([h["acc"] for h in history]))
    payload = {
        "config": {"method": "FedAvg", "attack": attack, "mal_frac": mal_frac, "rounds": rounds},
        "best_round_metrics": history[best_r_idx],
        "final_round_metrics": history[-1],
        "history": history
    }
    os.makedirs("results", exist_ok=True)
    with open(f"results/{save_name}.json", "w") as f:
        json.dump(payload, f, indent=2)
    print(f"Saved results/{save_name}.json")
    return payload

# ==============================================================================
# 2. Plain FedPC (Contrastive, No Trust) Run
# ==============================================================================
def run_fedpc(mal_frac=0.0, attack="none", rounds=ROUNDS_DEFAULT, save_name=""):
    print(f"\n=======================================================")
    print(f"RUNNING FEDPC (ROUNDS={rounds}): attack={attack}, mal_frac={mal_frac}")
    print(f"Output: results/{save_name}.json")
    print(f"=======================================================")
    torch.manual_seed(SEED); np.random.seed(SEED)
    num_mal = int(round(mal_frac * NUM_CLIENTS)) if attack != "none" else 0
    mal_set = set(np.random.default_rng(SEED).choice(NUM_CLIENTS, num_mal, replace=False).tolist())
    print("Malicious clients:", sorted(mal_set), "| attack:", attack)

    base_init = make_model().state_dict()
    cluster_models = [make_model() for _ in range(NUM_CLUSTERS)]
    for m in cluster_models:
        m.load_state_dict(base_init)

    client_model = make_model()
    model_mb = sum(p.numel() for p in cluster_models[0].parameters()) * 4 / 1e6

    client_assignments = [c % NUM_CLUSTERS for c in range(NUM_CLIENTS)]
    prev_assignments_for_churn = list(client_assignments)
    prev_client_prototypes = None
    prev_client_assignments = None
    prev_centroids = None

    history = []

    for r in range(1, rounds + 1):
        t0 = time.time()
        cstates = [{k: v.detach().clone() for k, v in m.state_dict().items()} for m in cluster_models]
        
        client_states = []
        client_prototypes = []
        client_con_losses = []
        
        for c in range(NUM_CLIENTS):
            k = client_assignments[c]
            client_model.load_state_dict(cstates[k])
            is_mal = c in mal_set
            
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
                flip=(is_mal and attack == "labelflip")
            )
            client_con_losses.append(con_loss)
            
            # Sign-flip attack handling
            if is_mal and attack == "signflip":
                st = {}
                init_c = cstates[k]
                for k_param, v in client_model.state_dict().items():
                    if v.is_floating_point():
                        init_val = init_c[k_param].cpu()
                        st[k_param] = init_val + SIGN_FLIP_SCALE * (v.cpu() - init_val)
                    else:
                        st[k_param] = v.detach().cpu().clone()
            else:
                st = {k_param: v.detach().cpu().clone() for k_param, v in client_model.state_dict().items()}
                
            client_states.append(st)
            protos = extract_prototypes(client_model, parts[c])
            client_prototypes.append(protos)
            
        prev_client_prototypes = client_prototypes
        prev_client_assignments = list(client_assignments)
        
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
        
        cluster_sizes = [0] * NUM_CLUSTERS
        for k in range(NUM_CLUSTERS):
            members = [c for c in range(NUM_CLIENTS) if client_assignments[c] == k]
            if members:
                eff_weights = [sizes[c] for c in members]
                cluster_sizes[k] = sum(eff_weights)
                new_st = fedavg([client_states[c] for c in members], eff_weights)
                cluster_models[k].load_state_dict(new_st)
            else:
                cluster_sizes[k] = 0
                
        cluster_metrics = []
        overall_acc, overall_pr, overall_rc, overall_f1 = 0.0, 0.0, 0.0, 0.0
        for k in range(NUM_CLUSTERS):
            c_acc, c_pr, c_rc, c_f1 = evaluate(cluster_models[k])
            cluster_metrics.append(dict(cluster=k, acc=c_acc, precision=c_pr, recall=c_rc, f1=c_f1, num_clients=client_assignments.count(k), data_size=cluster_sizes[k]))
            weight = cluster_sizes[k] / total_data_size
            overall_acc += weight * c_acc
            overall_pr += weight * c_pr
            overall_rc += weight * c_rc
            overall_f1 += weight * c_f1
            
        comm = 2 * NUM_CLIENTS * model_mb
        round_log = dict(
            round=r, acc=overall_acc, precision=overall_pr, recall=overall_rc, f1=overall_f1,
            cluster_reassignment_rate=churn, avg_contrastive_loss=float(np.mean(client_con_losses)),
            cluster_assignments=list(client_assignments), cluster_metrics=cluster_metrics,
            comm_mb=comm, seconds=time.time() - t0
        )
        history.append(round_log)
        c_accs_str = ", ".join([f"C{k}: {m['acc']:.4f}" for k, m in enumerate(cluster_metrics)])
        print(f"FedPC Round {r:2d} | Overall Acc {overall_acc:.4f} | [{c_accs_str}] | Churn: {churn:.2f} | {time.time() - t0:.0f}s")

        del cstates, client_states, client_con_losses, summary_vectors
        gc.collect()

    best_r_idx = int(np.argmax([h["acc"] for h in history]))
    payload = {
        "config": {"method": "FedPC", "attack": attack, "mal_frac": mal_frac, "rounds": rounds},
        "best_round_metrics": history[best_r_idx],
        "final_round_metrics": history[-1],
        "history": history
    }
    os.makedirs("results", exist_ok=True)
    with open(f"results/{save_name}.json", "w") as f:
        json.dump(payload, f, indent=2)
    print(f"Saved results/{save_name}.json")
    return payload

# ==============================================================================
# 3. TrustFedPC-Final Run
# ==============================================================================
def run_trustfedpc_final(mal_frac=0.0, attack="none", rounds=ROUNDS_DEFAULT, save_name=""):
    print(f"\n=======================================================")
    print(f"RUNNING TRUSTFEDPC-FINAL (ROUNDS={rounds}): attack={attack}, mal_frac={mal_frac}")
    print(f"Output: results/{save_name}.json")
    print(f"=======================================================")
    torch.manual_seed(SEED); np.random.seed(SEED)
    num_mal = int(round(mal_frac * NUM_CLIENTS)) if attack != "none" else 0
    mal_set = set(np.random.default_rng(SEED).choice(NUM_CLIENTS, num_mal, replace=False).tolist())
    print("Malicious clients:", sorted(mal_set), "| attack:", attack)

    base_init = make_model().state_dict()
    cluster_models = [make_model() for _ in range(NUM_CLUSTERS)]
    for m in cluster_models:
        m.load_state_dict(base_init)

    client_model = make_model()
    model_mb = sum(p.numel() for p in cluster_models[0].parameters()) * 4 / 1e6

    client_assignments = [c % NUM_CLUSTERS for c in range(NUM_CLIENTS)]
    prev_assignments_for_churn = list(client_assignments)
    prev_client_prototypes = None
    prev_client_assignments = None
    prev_centroids = None
    prev_smooth_trust = None

    history = []

    for r in range(1, rounds + 1):
        t0 = time.time()
        cstates = [{k: v.detach().clone() for k, v in m.state_dict().items()} for m in cluster_models]
        
        client_states = []
        client_prototypes = []
        client_con_losses = []
        
        for c in range(NUM_CLIENTS):
            k = client_assignments[c]
            client_model.load_state_dict(cstates[k])
            is_mal = c in mal_set
            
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
                flip=(is_mal and attack == "labelflip")
            )
            client_con_losses.append(con_loss)
            
            # Sign-flip attack handling
            if is_mal and attack == "signflip":
                st = {}
                init_c = cstates[k]
                for k_param, v in client_model.state_dict().items():
                    if v.is_floating_point():
                        init_val = init_c[k_param].cpu()
                        st[k_param] = init_val + SIGN_FLIP_SCALE * (v.cpu() - init_val)
                    else:
                        st[k_param] = v.detach().cpu().clone()
            else:
                st = {k_param: v.detach().cpu().clone() for k_param, v in client_model.state_dict().items()}
                
            client_states.append(st)
            protos = extract_prototypes(client_model, parts[c])
            client_prototypes.append(protos)
            
        prev_client_prototypes = client_prototypes
        prev_client_assignments = list(client_assignments)
        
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
        
        raw_trust_scores, has_collapse = compute_raw_trust_scores(client_prototypes, client_assignments)
        if prev_smooth_trust is None:
            smooth_trust_scores = list(raw_trust_scores)
        else:
            smooth_trust_scores = []
            for raw_t, prev_t in zip(raw_trust_scores, prev_smooth_trust):
                if raw_t < prev_t:
                    alpha_ema = EMA_ALPHA_DOWN
                else:
                    alpha_ema = EMA_ALPHA_UP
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
                    new_st = fedavg([client_states[c] for c in members], eff_weights)
                    cluster_models[k].load_state_dict(new_st)
            else:
                cluster_sizes[k] = 0
                
        cluster_metrics = []
        overall_acc, overall_pr, overall_rc, overall_f1 = 0.0, 0.0, 0.0, 0.0
        for k in range(NUM_CLUSTERS):
            c_acc, c_pr, c_rc, c_f1 = evaluate(cluster_models[k])
            cluster_metrics.append(dict(cluster=k, acc=c_acc, precision=c_pr, recall=c_rc, f1=c_f1, num_clients=client_assignments.count(k), data_size=cluster_sizes[k]))
            weight = cluster_sizes[k] / total_data_size
            overall_acc += weight * c_acc
            overall_pr += weight * c_pr
            overall_rc += weight * c_rc
            overall_f1 += weight * c_f1
            
        comm = 2 * NUM_CLIENTS * model_mb
        round_log = dict(
            round=r, acc=overall_acc, precision=overall_pr, recall=overall_rc, f1=overall_f1,
            cluster_reassignment_rate=churn, raw_trust_scores=raw_trust_scores,
            trust_scores=smooth_trust_scores, rejected_clients=sorted(rejected_clients),
            malicious_clients=sorted(mal_set), cluster_collapse_warning=has_collapse,
            cluster_assignments=list(client_assignments), cluster_metrics=cluster_metrics,
            comm_mb=comm, seconds=time.time() - t0
        )
        history.append(round_log)
        c_accs_str = ", ".join([f"C{k}: {m['acc']:.4f}" for k, m in enumerate(cluster_metrics)])
        mal_trust_str = f"MalTrust: {[round(smooth_trust_scores[m], 3) for m in sorted(mal_set)]}" if mal_set else ""
        rej_str = f"Rej: {sorted(rejected_clients)}" if rejected_clients else "Rej: None"
        print(f"TrustFedPC Round {r:2d} | Overall Acc {overall_acc:.4f} | [{c_accs_str}] | "
              f"Trust: [{min(smooth_trust_scores):.3f}..{max(smooth_trust_scores):.3f}] {mal_trust_str} | {rej_str} | {time.time() - t0:.0f}s")

        # --- Per-round memory cleanup ---
        # Explicitly release large per-round tensors before the next round
        # allocates new ones. Without this, GC lag under RAM pressure causes
        # old cstates/client_states (3-10 x ~44 MB model copies) to accumulate.
        del cstates, client_states, client_con_losses, summary_vectors
        gc.collect()

    best_r_idx = int(np.argmax([h["acc"] for h in history]))
    payload = {
        "config": {
            "method": "TrustFedPC-Final", "version": "Task8_FullScale",
            "attack": attack, "mal_frac": mal_frac,
            "ema_alpha_down": EMA_ALPHA_DOWN, "ema_alpha_up": EMA_ALPHA_UP,
            "z_threshold": Z_THRESHOLD, "num_clusters": NUM_CLUSTERS,
            "rounds": rounds, "lambda_contrastive": LAMBDA_CONTRASTIVE, "temperature": TEMPERATURE
        },
        "best_round_metrics": history[best_r_idx],
        "final_round_metrics": history[-1],
        "history": history
    }
    os.makedirs("results", exist_ok=True)
    with open(f"results/{save_name}.json", "w") as f:
        json.dump(payload, f, indent=2)
    print(f"Saved results/{save_name}.json")
    return payload

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--run_id", type=int, default=None, help="Run specific single run 1-18")
    args = parser.parse_args()
    
    # Define full 18-run matrix
    # Task 8: Runs 1-12 (20 rounds, label-flip)
    # Task 9: Runs 13-18 (10 rounds, sign-flip)
    RUNS = [
        # Task 8: FedAvg
        (1, "fedavg", "none", 0.0, 20, "fedavg_none_m0.0_final", 8),
        (2, "fedavg", "labelflip", 0.1, 20, "fedavg_labelflip_m0.1_final", 8),
        (3, "fedavg", "labelflip", 0.2, 20, "fedavg_labelflip_m0.2_final", 8),
        (4, "fedavg", "labelflip", 0.3, 20, "fedavg_labelflip_m0.3_final", 8),
        # Task 8: FedPC
        (5, "fedpc", "none", 0.0, 20, "fedpc_none_m0.0_final", 8),
        (6, "fedpc", "labelflip", 0.1, 20, "fedpc_labelflip_m0.1_final", 8),
        (7, "fedpc", "labelflip", 0.2, 20, "fedpc_labelflip_m0.2_final", 8),
        (8, "fedpc", "labelflip", 0.3, 20, "fedpc_labelflip_m0.3_final", 8),
        # Task 8: TrustFedPC-Final
        (9, "trustfedpc", "none", 0.0, 20, "trustfedpc_none_m0.0_final", 8),
        (10, "trustfedpc", "labelflip", 0.1, 20, "trustfedpc_labelflip_m0.1_final", 8),
        (11, "trustfedpc", "labelflip", 0.2, 20, "trustfedpc_labelflip_m0.2_final", 8),
        (12, "trustfedpc", "labelflip", 0.3, 20, "trustfedpc_labelflip_m0.3_final", 8),
        
        # Task 9: FedPC (sign-flip, 10 rounds)
        (13, "fedpc", "signflip", 0.1, 10, "fedpc_signflip_m0.1", 9),
        (14, "fedpc", "signflip", 0.2, 10, "fedpc_signflip_m0.2", 9),
        (15, "fedpc", "signflip", 0.3, 10, "fedpc_signflip_m0.3", 9),
        # Task 9: TrustFedPC-Final (sign-flip, 10 rounds)
        (16, "trustfedpc", "signflip", 0.1, 10, "trustfedpc_signflip_m0.1", 9),
        (17, "trustfedpc", "signflip", 0.2, 10, "trustfedpc_signflip_m0.2", 9),
        (18, "trustfedpc", "signflip", 0.3, 10, "trustfedpc_signflip_m0.3", 9),
    ]
    
    selected_runs = RUNS if args.run_id is None else [r for r in RUNS if r[0] == args.run_id]
    
    session_t0 = time.time()
    for idx, (rid, method, att, m_frac, r_count, s_name, task_id) in enumerate(selected_runs):
        run_t0 = time.time()
        print(f"\n=======================================================")
        print(f">>> STARTING RUN {rid}/18: {method}_{att}_m{m_frac} (Task {task_id}, Rounds={r_count})")
        print(f"=======================================================")
        
        if method == "fedavg":
            res = run_fedavg(mal_frac=m_frac, attack=att, rounds=r_count, save_name=s_name)
        elif method == "fedpc":
            res = run_fedpc(mal_frac=m_frac, attack=att, rounds=r_count, save_name=s_name)
        elif method == "trustfedpc":
            res = run_trustfedpc_final(mal_frac=m_frac, attack=att, rounds=r_count, save_name=s_name)
            
        run_elapsed = time.time() - run_t0
        total_elapsed = time.time() - session_t0
        
        # Calculate remaining estimate
        runs_done = idx + 1
        runs_left = len(selected_runs) - runs_done
        avg_time_per_run = total_elapsed / runs_done
        est_remaining = avg_time_per_run * runs_left
        pct_done = (rid / 18.0) * 100.0
        
        final_acc = res["final_round_metrics"]["acc"] * 100.0
        best_acc = res["best_round_metrics"]["acc"] * 100.0
        
        run_m, run_s = divmod(int(run_elapsed), 60)
        tot_m, tot_s = divmod(int(total_elapsed), 60)
        rem_m, rem_s = divmod(int(est_remaining), 60)
        
        # PROACTIVE PROGRESS UPDATE
        print(f"\n---")
        print(f"[Run {rid} / 18 complete] {method}_{att}_m{m_frac} (Task {task_id})")
        print(f"Result: final_acc={final_acc:.2f}%, best_acc={best_acc:.2f}%")
        print(f"Time taken this run: {run_m}m {run_s}s")
        print(f"Total elapsed so far: {tot_m}m {tot_s}s")
        print(f"Estimated remaining: {rem_m}m {rem_s}s")
        print(f"Work completed so far (%): {pct_done:.1f}%")
        print(f"---\n")
