import os, pickle
import numpy as np
import matplotlib.pyplot as plt
from medmnist import PathMNIST

NUM_CLIENTS = 10
ALPHA = 0.5      # smaller = more non-IID (try 0.1, 0.5, 1.0)
SEED = 0

def dirichlet_partition(labels, num_clients, alpha, seed=0, min_size=10):
    rng = np.random.default_rng(seed)
    num_classes = labels.max() + 1
    while True:
        client_idx = [[] for _ in range(num_clients)]
        for c in range(num_classes):
            idx = np.where(labels == c)[0]
            rng.shuffle(idx)
            props = rng.dirichlet(alpha * np.ones(num_clients))
            cuts = (np.cumsum(props) * len(idx)).astype(int)[:-1]
            for k, part in enumerate(np.split(idx, cuts)):
                client_idx[k].extend(part.tolist())
        if min(len(x) for x in client_idx) >= min_size:
            break
    return [np.array(x) for x in client_idx]

train = PathMNIST(split="train", download=False, size=64)
labels = train.labels.squeeze()
num_classes = labels.max() + 1

parts = dirichlet_partition(labels, NUM_CLIENTS, ALPHA, SEED)

# class counts per client
counts = np.array([np.bincount(labels[p], minlength=num_classes) for p in parts])
print("Samples per client:", [len(p) for p in parts])
print(counts)

# save the split so every method (FedAvg, FedPC, TrustFedPC) uses the SAME clients
os.makedirs("data", exist_ok=True)
with open(f"data/partition_c{NUM_CLIENTS}_a{ALPHA}.pkl", "wb") as f:
    pickle.dump(parts, f)

# plot class distribution per client
plt.figure(figsize=(9, 4))
bottom = np.zeros(NUM_CLIENTS)
for c in range(num_classes):
    plt.bar(range(NUM_CLIENTS), counts[:, c], bottom=bottom, label=f"class {c}")
    bottom += counts[:, c]
plt.xlabel("Client"); plt.ylabel("Samples")
plt.title(f"Non-IID split (Dirichlet alpha={ALPHA})")
plt.legend(fontsize=6, ncol=3)
plt.tight_layout()
plt.savefig("data/partition.png", dpi=150)
print("Saved partition and plot in data/")
