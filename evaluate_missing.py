"""
Evaluate the 4 missing AIGI/TEST subsets that have a nested category structure:
  cyclegan/  → apple, horse, orange, summer, winter, zebra
  progan/    → airplane, bicycle, bird, ... (20 categories)
  stylegan/  → bedroom, car, cat
  stylegan2/ → car, cat, church, horse

Each category folder contains 0_real/ and 1_fake/.
Results are appended to results_summary.txt.
"""

import os
import sys
import torch
import numpy as np
from PIL import Image
from tqdm import tqdm
from sklearn.metrics import roc_auc_score, accuracy_score, average_precision_score
from transformers import CLIPImageProcessor
from torch.utils.data import Dataset, DataLoader
from model import DeeCLIP
from compat import remap_checkpoint_keys
import datetime

os.environ["CUDA_VISIBLE_DEVICES"] = "2"
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

RANDOM_SEED = 42
torch.manual_seed(RANDOM_SEED)
np.random.seed(RANDOM_SEED)
if torch.cuda.is_available():
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

PROGRESS_LOG = "progress_log.txt"
RESULTS_FILE = "results_summary.txt"
AIGI_ROOT = "/data/kutub/datasets/AIGI/TEST"
MISSING = ["cyclegan", "progan", "stylegan", "stylegan2"]


def log(msg):
    ts = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    line = f"[{ts}] {msg}"
    print(line, flush=True)
    with open(PROGRESS_LOG, "a") as f:
        f.write(line + "\n")


class FolderDataset(Dataset):
    """Loads all images under real_root/**/  (label=0) and fake_root/**/ (label=1).
    Handles both flat (root/img.png) and nested (root/category/img.png) layouts.
    """
    EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tiff"}

    def __init__(self, real_root, fake_root):
        self.processor = CLIPImageProcessor.from_pretrained("openai/clip-vit-large-patch14")
        self.samples = []
        for path in sorted(self._collect(real_root)):
            self.samples.append((path, 0))
        for path in sorted(self._collect(fake_root)):
            self.samples.append((path, 1))

    def _collect(self, root):
        paths = []
        for dirpath, _, files in os.walk(root):
            for f in files:
                if os.path.splitext(f)[1].lower() in self.EXTS:
                    paths.append(os.path.join(dirpath, f))
        return paths

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        path, label = self.samples[idx]
        try:
            img = Image.open(path).convert("RGB")
            tensor = self.processor(images=img, return_tensors="pt")["pixel_values"][0]
        except Exception:
            tensor = torch.zeros(3, 224, 224)
        return tensor, label


def evaluate_dataset(model, real_root, fake_root, name, batch_size=32):
    log(f"  Evaluating: {name}")
    ds = FolderDataset(real_root, fake_root)
    n_real = sum(1 for _, l in ds.samples if l == 0)
    n_fake = sum(1 for _, l in ds.samples if l == 1)
    log(f"  Images: {n_real} real, {n_fake} fake (total={len(ds)})")

    loader = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=4, pin_memory=True)
    all_labels, all_probs = [], []

    model.eval()
    with torch.no_grad():
        for imgs, labels in tqdm(loader, desc=name, leave=False):
            imgs = imgs.to(device)
            _, _, logits = model(imgs, train=False)
            probs = torch.sigmoid(logits).squeeze(-1).cpu().numpy()
            all_probs.extend(probs.tolist())
            all_labels.extend(labels.numpy().tolist())

    labels_arr = np.array(all_labels)
    probs_arr  = np.array(all_probs)
    preds_arr  = (probs_arr > 0.5).astype(int)

    real_mask = labels_arr == 0
    fake_mask = labels_arr == 1

    auc      = roc_auc_score(labels_arr, probs_arr) * 100
    acc      = accuracy_score(labels_arr, preds_arr) * 100
    ap       = average_precision_score(labels_arr, probs_arr) * 100
    real_acc = accuracy_score(labels_arr[real_mask], preds_arr[real_mask]) * 100 if real_mask.sum() > 0 else 0.0
    fake_acc = accuracy_score(labels_arr[fake_mask], preds_arr[fake_mask]) * 100 if fake_mask.sum() > 0 else 0.0
    bal_acc  = (real_acc + fake_acc) / 2.0

    log(f"  RESULT {name}: AUC={auc:.2f}% ACC={acc:.2f}% AP={ap:.2f}% "
        f"RealAcc={real_acc:.2f}% FakeAcc={fake_acc:.2f}% BalAcc={bal_acc:.2f}%")

    return {"dataset": name, "n_real": int(n_real), "n_fake": int(n_fake),
            "auc": auc, "acc": acc, "ap": ap,
            "real_acc": real_acc, "fake_acc": fake_acc, "bal_acc": bal_acc}


def append_to_summary(new_results):
    """Append new results rows to the existing results_summary.txt."""
    header = (f"{'Dataset':<25} {'N_real':>7} {'N_fake':>7} {'AUC%':>8} {'ACC%':>8} "
              f"{'AP%':>8} {'RealAcc%':>10} {'FakeAcc%':>10} {'BalAcc%':>9}")
    sep = "-" * len(header)

    lines = [
        "",
        "## Supplemental: Missing AIGI/TEST Subsets (nested category structure)",
        f"## Added: {datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
        "",
        header,
        sep,
    ]
    for r in new_results:
        lines.append(
            f"{r['dataset']:<25} {r['n_real']:>7} {r['n_fake']:>7} "
            f"{r['auc']:>8.2f} {r['acc']:>8.2f} {r['ap']:>8.2f} "
            f"{r['real_acc']:>10.2f} {r['fake_acc']:>10.2f} {r['bal_acc']:>9.2f}"
        )
    # aggregate mean
    lines.append(sep)
    lines.append(
        f"{'Missing 4 (mean)':<25} {sum(r['n_real'] for r in new_results):>7} "
        f"{sum(r['n_fake'] for r in new_results):>7} "
        f"{np.mean([r['auc']  for r in new_results]):>8.2f} "
        f"{np.mean([r['acc']  for r in new_results]):>8.2f} "
        f"{np.mean([r['ap']   for r in new_results]):>8.2f} "
        f"{np.mean([r['real_acc'] for r in new_results]):>10.2f} "
        f"{np.mean([r['fake_acc'] for r in new_results]):>10.2f} "
        f"{np.mean([r['bal_acc']  for r in new_results]):>9.2f}"
    )
    lines.append("=" * 90)

    with open(RESULTS_FILE, "a") as f:
        f.write("\n".join(lines) + "\n")
    log(f"Results appended to {RESULTS_FILE}")


def main():
    log("=" * 70)
    log("Evaluating 4 missing AIGI/TEST subsets (nested structure)")
    log("=" * 70)

    log("Loading DeeCLIP model...")
    model = DeeCLIP(layer_indices=[1, 3, 5, 8, 10, 13, 15, 17, 19, 21, 22, 23]).to(device)
    state = torch.load("weights/deeclip_weight_complete_with_lora_5.pth", map_location=device)
    state = remap_checkpoint_keys(state)
    missing, unexpected = model.load_state_dict(state, strict=False)
    log(f"  Checkpoint: {len(missing)} missing, {len(unexpected)} unexpected keys")
    model.eval()

    results = []
    for name in MISSING:
        root = os.path.join(AIGI_ROOT, name)
        # Aggregate all category subfolders into a single real/fake pool
        real_root = root  # FolderDataset._collect walks all 0_real subdirs recursively
        fake_root = root  # same for 1_fake

        # Build manually to separate real/fake across nested structure
        exts = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tiff"}
        real_paths, fake_paths = [], []
        for category in sorted(os.listdir(root)):
            cat_path = os.path.join(root, category)
            if not os.path.isdir(cat_path):
                continue
            real_dir = os.path.join(cat_path, "0_real")
            fake_dir = os.path.join(cat_path, "1_fake")
            if os.path.isdir(real_dir):
                for f in os.listdir(real_dir):
                    if os.path.splitext(f)[1].lower() in exts:
                        real_paths.append(os.path.join(real_dir, f))
            if os.path.isdir(fake_dir):
                for f in os.listdir(fake_dir):
                    if os.path.splitext(f)[1].lower() in exts:
                        fake_paths.append(os.path.join(fake_dir, f))

        log(f"\n[{MISSING.index(name)+1}/4] {name}: {len(real_paths)} real, {len(fake_paths)} fake")

        # Create a simple inline dataset from path lists
        class PathDataset(Dataset):
            def __init__(self, real_p, fake_p):
                self.processor = CLIPImageProcessor.from_pretrained("openai/clip-vit-large-patch14")
                self.samples = [(p, 0) for p in real_p] + [(p, 1) for p in fake_p]
            def __len__(self): return len(self.samples)
            def __getitem__(self, idx):
                path, label = self.samples[idx]
                try:
                    img = Image.open(path).convert("RGB")
                    tensor = self.processor(images=img, return_tensors="pt")["pixel_values"][0]
                except Exception:
                    tensor = torch.zeros(3, 224, 224)
                return tensor, label

        ds = PathDataset(real_paths, fake_paths)
        loader = DataLoader(ds, batch_size=32, shuffle=False, num_workers=4, pin_memory=True)

        all_labels, all_probs = [], []
        with torch.no_grad():
            for imgs, labels in tqdm(loader, desc=name, leave=False):
                imgs = imgs.to(device)
                _, _, logits = model(imgs, train=False)
                probs = torch.sigmoid(logits).squeeze(-1).cpu().numpy()
                all_probs.extend(probs.tolist())
                all_labels.extend(labels.numpy().tolist())

        labels_arr = np.array(all_labels)
        probs_arr  = np.array(all_probs)
        preds_arr  = (probs_arr > 0.5).astype(int)
        real_mask  = labels_arr == 0
        fake_mask  = labels_arr == 1

        auc      = roc_auc_score(labels_arr, probs_arr) * 100
        acc      = accuracy_score(labels_arr, preds_arr) * 100
        ap       = average_precision_score(labels_arr, probs_arr) * 100
        real_acc = accuracy_score(labels_arr[real_mask], preds_arr[real_mask]) * 100
        fake_acc = accuracy_score(labels_arr[fake_mask], preds_arr[fake_mask]) * 100
        bal_acc  = (real_acc + fake_acc) / 2.0

        r = {"dataset": f"AIGI/{name}", "n_real": len(real_paths), "n_fake": len(fake_paths),
             "auc": auc, "acc": acc, "ap": ap,
             "real_acc": real_acc, "fake_acc": fake_acc, "bal_acc": bal_acc}
        results.append(r)
        log(f"  RESULT AIGI/{name}: AUC={auc:.2f}% ACC={acc:.2f}% AP={ap:.2f}% "
            f"RealAcc={real_acc:.2f}% FakeAcc={fake_acc:.2f}% BalAcc={bal_acc:.2f}%")

    append_to_summary(results)
    log("\nDone. All 4 missing subsets evaluated.")


if __name__ == "__main__":
    main()
