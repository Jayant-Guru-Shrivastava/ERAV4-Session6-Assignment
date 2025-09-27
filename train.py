# train.py
import argparse, random
import torch, torch.nn as nn, torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

from model1 import Model_1, count_params as count_params_1
from model2 import Model_2, count_params as count_params_2
from model3 import Model_3, count_params as count_params_3

def set_seed(seed=0):
    random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True; torch.backends.cudnn.benchmark = False

def get_datasets(root="./.torch_datasets", augment=True):
    mean, std = (0.1307,), (0.3081,)
    aug = [transforms.RandomRotation(degrees=7)] if augment else []
    train_tfms = transforms.Compose(aug + [transforms.ToTensor(), transforms.Normalize(mean, std)])
    test_tfms  = transforms.Compose([transforms.ToTensor(), transforms.Normalize(mean, std)])
    tr = datasets.MNIST(root, train=True,  download=True, transform=train_tfms)
    te = datasets.MNIST(root, train=False, download=True, transform=test_tfms)
    return tr, te

@torch.no_grad()
def evaluate(model, loader, device):
    model.eval()
    total = correct = 0; loss_sum = 0.0
    ce = nn.CrossEntropyLoss()
    for x,y in loader:
        x,y = x.to(device), y.to(device)
        out = model(x); loss = ce(out,y)
        loss_sum += loss.item()*x.size(0)
        correct += (out.argmax(1)==y).sum().item()
        total += y.size(0)
    return loss_sum/total, correct/total

def train_one_epoch(model, loader, opt, sch, device):
    model.train()
    total = correct = 0; loss_sum = 0.0
    ce = nn.CrossEntropyLoss(label_smoothing=0.02)  # smoothing in TRAIN ONLY
    for x,y in loader:
        x,y = x.to(device), y.to(device)
        opt.zero_grad(set_to_none=True)
        out = model(x); loss = ce(out,y)
        loss.backward(); opt.step()
        if sch: sch.step()
        loss_sum += loss.item()*x.size(0)
        correct += (out.argmax(1)==y).sum().item()
        total += y.size(0)
    return loss_sum/total, correct/total

def get_model(name: str):
    if name == "Model_1": return Model_1(), count_params_1
    if name == "Model_2": return Model_2(), count_params_2
    if name == "Model_3": return Model_3(), count_params_3
    raise ValueError("Unknown model name: " + name)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Model_3", choices=["Model_1","Model_2","Model_3"])
    ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--batch_size", type=int, default=256)
    ap.add_argument("--max_lr", type=float, default=0.6)
    ap.add_argument("--augment", action="store_true")
    ap.add_argument("--no_augment", dest="augment", action="store_false")
    ap.set_defaults(augment=True)  # same recipe for all models
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--root", default="./.torch_datasets")
    args = ap.parse_args()

    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Device:", device)

    tr_ds, te_ds = get_datasets(root=args.root, augment=args.augment)
    tr = DataLoader(tr_ds, batch_size=args.batch_size, shuffle=True, num_workers=2, pin_memory=True)
    te = DataLoader(te_ds, batch_size=1024, shuffle=False, num_workers=2, pin_memory=True)

    model, count_fn = get_model(args.model)
    model = model.to(device)
    params = count_fn(model)
    print(model); print("Params:", params)
    assert params <= 8000, "Param budget exceeded (>8000)"

    base_lr = args.max_lr / 10.0
    opt = optim.SGD(model.parameters(), lr=base_lr, momentum=0.9, nesterov=True, weight_decay=2e-4)
    sch = optim.lr_scheduler.OneCycleLR(
        opt, max_lr=args.max_lr, epochs=args.epochs, steps_per_epoch=len(tr),
        pct_start=0.2, anneal_strategy="cos", div_factor=args.max_lr/base_lr, final_div_factor=10.0
    )

    best = 0.0; last3 = []
    for ep in range(1, args.epochs+1):
        trl, tra = train_one_epoch(model, tr, opt, sch, device)
        tel, tea = evaluate(model, te, device)
        last3.append(tea); last3 = last3[-3:]
        print(f"Epoch {ep:02d}/{args.epochs} | train_loss {trl:.4f} acc {tra*100:.2f}% | test_loss {tel:.4f} acc {tea*100:.2f}%")
        if tea > best: best = tea
        if len(last3)==3 and all(a>=0.994 for a in last3):
            print("Consistency criterion met: last 3 epochs ≥ 99.4%. Stopping.")
            break

    print(f"Best Test: {best*100:.2f}% (Params: {params}, Epochs used: {ep})")

if __name__ == "__main__":
    main()
