from medmnist import PathMNIST

train = PathMNIST(split="train", download=True, size=64)
val   = PathMNIST(split="val",   download=True, size=64)
test  = PathMNIST(split="test",  download=True, size=64)

print(len(train), len(val), len(test))
img, label = train[0]
print(img.size, label)