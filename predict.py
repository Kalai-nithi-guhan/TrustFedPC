import torch, torchvision, matplotlib.pyplot as plt
from medmnist import PathMNIST, INFO

names = INFO["pathmnist"]["label"]          # {'0': 'adipose', ...}
device = "cuda" if torch.cuda.is_available() else "cpu"

model = torchvision.models.resnet18(num_classes=9)
model.load_state_dict(torch.load("results/fedavg_none_m0.0.pth", map_location="cpu"))
model.to(device).eval()

test = PathMNIST(split="test", download=False, size=64)

fig, axes = plt.subplots(2, 4, figsize=(12, 6))
for ax, i in zip(axes.flat, range(0, 8 * 500, 500)):    # 8 spread-out test images
    img, label = test[i]
    x = torch.from_numpy(test.imgs[i]).permute(2, 0, 1).float().unsqueeze(0)
    x = ((x / 255 - 0.5) / 0.5).to(device)
    with torch.no_grad():
        prob = torch.softmax(model(x), 1)[0]
    pred = int(prob.argmax())
    ax.imshow(img); ax.axis("off")
    ax.set_title(f"True: {names[str(int(label[0]))][:18]}\n"
                 f"Pred: {names[str(pred)][:18]} ({prob[pred]:.0%})",
                 fontsize=8, color="green" if pred == int(label[0]) else "red")
plt.tight_layout(); plt.savefig("results/predictions.png", dpi=150); plt.show()