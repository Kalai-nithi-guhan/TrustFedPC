import json, os, pickle, time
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
ROUNDS, LOCAL_EPOCHS, BS, LR = 10, 1, 64, 0.01
SEED = 0

# ---- attack settings (kept for compatibility) ----
MAL_FRAC = 0.0            # 0.0, 0.1, 0.2, 0.3
ATTACK = "none"           # "none", "labelflip", "signflip"
SIGN_FLIP_SCALE = -1.0    # strength of sign-flip attack
SCALE = 1.0               # negation scale factor
# --------------------------------------------------

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
use_amp = device.type == "cuda"
print("Device:", device)
torch.manual_seed(SEED); np.random.seed(SEED)

num_mal = int(round(MAL_FRAC * NUM_CLIENTS)) if ATTACK != "none" else 0
mal_set = set(np.random.default_rng(SEED).choice(NUM_CLIENTS, num_mal, replace=False).tolist())
print("Malicious clients:", sorted(mal_set), "| attack:", ATTACK)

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
    return (xb.to(device, non_blocking=True).float() / 255 - 0.5) / 0.5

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
    
    # Pre-move and normalize positive prototypes to device if available
    own_protos_norm = {}
    if own_protos is not None:
        for c_id, p in own_protos.items():
            p_dev = p.to(device).float()
            own_protos_norm[c_id] = nn.functional.normalize(p_dev, p=2, dim=0)
            
    # Pre-move and normalize negative prototypes to device if available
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
                y = 8 - y          # label-flipping attack (9 classes)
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
                            z_c = feat_norm[mask]  # [B_c, 512]
                            p_pos = own_protos_norm[c_cls].unsqueeze(0)  # [1, 512]
                            p_negs = cluster_negs_norm[c_cls]  # [M, 512]
                            
                            pos_sim = torch.sum(z_c * p_pos, dim=1, keepdim=True) / TEMPERATURE  # [B_c, 1]
                            neg_sim = torch.matmul(z_c, p_negs.T) / TEMPERATURE                  # [B_c, M]
                            logits = torch.cat([pos_sim, neg_sim], dim=1)                       # [B_c, 1 + M]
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

def fedavg(states, weights):
    w = torch.tensor(weights, dtype=torch.float32)
    w = w / w.sum()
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

# Initialize K cluster models with identical initial weights
base_init = make_model().state_dict()
cluster_models = [make_model() for _ in range(NUM_CLUSTERS)]
for m in cluster_models:
    m.load_state_dict(base_init)

client_model = make_model()
param_keys = {n for n, _ in client_model.named_parameters()}
model_mb = sum(p.numel() for p in cluster_models[0].parameters()) * 4 / 1e6

# Initial cluster assignment: round-robin
client_assignments = [c % NUM_CLUSTERS for c in range(NUM_CLIENTS)]
prev_client_prototypes = None
prev_client_assignments = None

history = []

for r in range(1, ROUNDS + 1):
    t0 = time.time()
    
    # Store cluster model states (GPU and CPU copies)
    cstates = [{k: v.detach().clone() for k, v in m.state_dict().items()} for m in cluster_models]
    c_cpu = [{k: v.cpu() for k, v in cs.items()} for cs in cstates]
    
    client_states = []
    client_prototypes = []
    client_con_losses = []
    
    if r == 1:
        print("[Round 1] No prior prototypes available -> skipping contrastive loss (cross-entropy only).")
    
    # 1. Local training & prototype extraction per client
    for c in range(NUM_CLIENTS):
        k = client_assignments[c]
        client_model.load_state_dict(cstates[k])
        is_mal = c in mal_set
        
        # Build contrastive prototype context for client c if past prototypes exist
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
                            
                # Fallback: if cluster has fewer than 2 distinct classes, borrow from global pool
                if len(negs_list) == 0:
                    for m_all in range(NUM_CLIENTS):
                        for cls_id, proto in prev_client_prototypes[m_all].items():
                            if cls_id != y_class:
                                negs_list.append(proto)
                                
                cluster_neg_protos[y_class] = torch.stack(negs_list) if negs_list else None
                
        con_loss = local_train(
            client_model,
            parts[c],
            own_protos=own_protos,
            cluster_neg_protos=cluster_neg_protos,
            flip=(is_mal and ATTACK == "labelflip")
        )
        client_con_losses.append(con_loss)
        
        st = {k_param: v.detach().cpu().clone() for k_param, v in client_model.state_dict().items()}
        if is_mal and ATTACK == "signflip":
            for k_param in param_keys:
                st[k_param] = c_cpu[k][k_param] - SCALE * (st[k_param] - c_cpu[k][k_param])
        client_states.append(st)
        
        protos = extract_prototypes(client_model, parts[c])
        client_prototypes.append(protos)
        
    # Store prototypes and assignments for next round's contrastive loss
    prev_client_prototypes = client_prototypes
    prev_client_assignments = list(client_assignments)
    
    # 2. Server-side clustering based on prototype summary vectors
    # Summary vector: 9 * 512 concatenated class prototype vector (0 for absent classes)
    summary_vectors = []
    for c in range(NUM_CLIENTS):
        vec = np.zeros(9 * 512, dtype=np.float32)
        for class_id, p in client_prototypes[c].items():
            vec[class_id * 512 : (class_id + 1) * 512] = p.numpy()
        summary_vectors.append(vec)
    summary_vectors = np.stack(summary_vectors, axis=0)
    
    kmeans = KMeans(n_clusters=NUM_CLUSTERS, random_state=SEED + r, n_init=10)
    client_assignments = kmeans.fit_predict(summary_vectors).tolist()
    
    # 3. Cluster-wise aggregation
    cluster_sizes = [0] * NUM_CLUSTERS
    for k in range(NUM_CLUSTERS):
        members = [c for c in range(NUM_CLIENTS) if client_assignments[c] == k]
        if members:
            w_members = [sizes[c] for c in members]
            cluster_sizes[k] = sum(w_members)
            new_st = fedavg([client_states[c] for c in members], w_members)
            cluster_models[k].load_state_dict(new_st)
        else:
            cluster_sizes[k] = 0
            
    # 4. Evaluation: per-cluster and weighted overall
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
        round=r,
        acc=overall_acc,
        precision=overall_pr,
        recall=overall_rc,
        f1=overall_f1,
        contrastive_losses=client_con_losses,
        avg_contrastive_loss=float(np.mean(client_con_losses)),
        cluster_assignments=list(client_assignments),
        cluster_metrics=cluster_metrics,
        comm_mb=comm,
        seconds=time.time() - t0
    )
    history.append(round_log)
    
    c_accs_str = ", ".join([f"C{k}: {m['acc']:.4f}" for k, m in enumerate(cluster_metrics)])
    print(f"Round {r:2d} | Overall Acc {overall_acc:.4f} | [{c_accs_str}] | "
          f"ConLoss: {np.mean(client_con_losses):.4f} | Assign: {client_assignments} | {time.time() - t0:.0f}s")

os.makedirs("results", exist_ok=True)
tag = f"{ATTACK}_m{MAL_FRAC}_contrastive"
with open(f"results/fedpc_{tag}.json", "w") as f:
    json.dump(history, f, indent=2)
print(f"Saved results/fedpc_{tag}.json")

for k in range(NUM_CLUSTERS):
    pth_path = f"results/fedpc_cluster{k}_{tag}.pth"
    torch.save(cluster_models[k].state_dict(), pth_path)
    print(f"Saved {pth_path}")
