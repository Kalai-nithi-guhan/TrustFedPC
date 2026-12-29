import json, os, pickle, time
import numpy as np
import torch, torch.nn as nn
import torchvision
from medmnist import PathMNIST
from sklearn.metrics import accuracy_score, precision_recall_fscore_support

NUM_CLIENTS, ALPHA = 10, 0.5
ROUNDS, LOCAL_EPOCHS, BS, LR = 20, 1, 64, 0.01
SEED = 0

# ---- attack settings (change these per run) ----
MAL_FRAC = 0.0            # 0.0, 0.1, 0.2, 0.3
ATTACK = "none"           # "none", "labelflip", "signflip"
SCALE = 3.0               # strength of sign-flip attack
# ------------------------------------------------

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

def prep(xb):
    return (xb.to(device, non_blocking=True).float() / 255 - 0.5) / 0.5

def make_model():
    return torchvision.models.resnet18(num_classes=9).to(device)

def local_train(model, idx, flip=False):
    model.train()
    opt = torch.optim.SGD(model.parameters(), lr=LR, momentum=0.9)
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    loss_fn = nn.CrossEntropyLoss()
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
                loss = loss_fn(model(x), y)
            scaler.scale(loss).backward()
            scaler.step(opt); scaler.update()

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

global_model, client_model = make_model(), make_model()
param_keys = {n for n, _ in client_model.named_parameters()}
model_mb = sum(p.numel() for p in global_model.parameters()) * 4 / 1e6
history = []

for r in range(1, ROUNDS + 1):
    t0 = time.time()
    gstate = {k: v.detach().clone() for k, v in global_model.state_dict().items()}
    g_cpu = {k: v.cpu() for k, v in gstate.items()}
    states = []
    for c in range(NUM_CLIENTS):
        client_model.load_state_dict(gstate)
        is_mal = c in mal_set
        local_train(client_model, parts[c], flip=(is_mal and ATTACK == "labelflip"))
        st = {k: v.detach().cpu().clone() for k, v in client_model.state_dict().items()}
        if is_mal and ATTACK == "signflip":          # model-poisoning attack
            for k in param_keys:
                st[k] = g_cpu[k] - SCALE * (st[k] - g_cpu[k])
        states.append(st)
    global_model.load_state_dict(fedavg(states, sizes))

    acc, pr, rc, f1 = evaluate(global_model)
    comm = 2 * NUM_CLIENTS * model_mb          # download + upload per round (MB)
    history.append(dict(round=r, acc=acc, precision=pr, recall=rc, f1=f1,
                        comm_mb=comm, seconds=time.time() - t0))
    print(f"Round {r:2d} | acc {acc:.4f} | P {pr:.4f} | R {rc:.4f} | F1 {f1:.4f} "
          f"| {time.time() - t0:.0f}s")

os.makedirs("results", exist_ok=True)
tag = f"{ATTACK}_m{MAL_FRAC}"
with open(f"results/fedavg_{tag}.json", "w") as f:
    json.dump(history, f, indent=2)
print(f"Saved results/fedavg_{tag}.json")
torch.save(global_model.state_dict(), f"results/fedavg_{tag}.pth")
print(f"Saved results/fedavg_{tag}.pth")