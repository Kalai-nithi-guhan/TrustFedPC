from medmnist import PathMNIST, INFO

train = PathMNIST(split="train", download=False, size=64)
train.montage(length=10).save("data/montage.png")   # 10x10 grid of images
print(INFO["pathmnist"]["label"])                     # class names