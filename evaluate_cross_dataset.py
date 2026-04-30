"""
Cross-dataset evaluation for DeeCLIP.
Evaluates on:
  1. Deepfake_eval: /data/saad/datasets/images/image_eval24
  2. ReWIND:        /data/saad/datasets/images/ancestree/ReWIND
  3. AIGI/TEST:     /data/kutub/datasets/AIGI/TEST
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


def log(msg):
    ts = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    line = f"[{ts}] {msg}"
    print(line, flush=True)
    with open(PROGRESS_LOG, "a") as f:
        f.write(line + "\n")


class FolderDataset(Dataset):
    """Loads images from real_dir (label=0) and fake_dir (label=1)."""
    def __init__(self, real_dir, fake_dir):
        self.processor = CLIPImageProcessor.from_pretrained("openai/clip-vit-large-patch14")
        self.samples = []
        exts = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tiff"}
        for path in sorted(self._collect(real_dir)):
            self.samples.append((path, 0))
        for path in sorted(self._collect(fake_dir)):
            self.samples.append((path, 1))

    def _collect(self, root):
        paths = []
        for dirpath, _, files in os.walk(root):
            for f in files:
                if os.path.splitext(f)[1].lower() in {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tiff"}:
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


def evaluate_dataset(model, real_dir, fake_dir, dataset_name, batch_size=32):
    log(f"  Loading dataset: {dataset_name}")
    ds = FolderDataset(real_dir, fake_dir)
    n_real = sum(1 for _, l in ds.samples if l == 0)
    n_fake = sum(1 for _, l in ds.samples if l == 1)
    log(f"  Images: {n_real} real, {n_fake} fake  (total={len(ds)})")

    loader = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=4, pin_memory=True)

    all_labels, all_probs = [], []
    model.eval()
    with torch.no_grad():
        for imgs, labels in tqdm(loader, desc=dataset_name, leave=False):
            imgs = imgs.to(device)
            _, _, logits = model(imgs, train=False)
            probs = torch.sigmoid(logits).squeeze(-1).cpu().numpy()
            all_probs.extend(probs.tolist())
            all_labels.extend(labels.numpy().tolist())

    labels_arr = np.array(all_labels)
    probs_arr = np.array(all_probs)
    preds_arr = (probs_arr > 0.5).astype(int)

    real_mask = labels_arr == 0
    fake_mask = labels_arr == 1

    auc   = roc_auc_score(labels_arr, probs_arr) * 100
    acc   = accuracy_score(labels_arr, preds_arr) * 100
    ap    = average_precision_score(labels_arr, probs_arr) * 100
    real_acc = accuracy_score(labels_arr[real_mask], preds_arr[real_mask]) * 100 if real_mask.sum() > 0 else 0.0
    fake_acc = accuracy_score(labels_arr[fake_mask], preds_arr[fake_mask]) * 100 if fake_mask.sum() > 0 else 0.0
    bal_acc = (real_acc + fake_acc) / 2.0

    result = {
        "dataset": dataset_name,
        "n_real": int(n_real), "n_fake": int(n_fake),
        "auc": auc, "acc": acc, "ap": ap,
        "real_acc": real_acc, "fake_acc": fake_acc, "bal_acc": bal_acc,
    }
    log(f"  RESULT {dataset_name}: AUC={auc:.2f}% ACC={acc:.2f}% AP={ap:.2f}% "
        f"RealAcc={real_acc:.2f}% FakeAcc={fake_acc:.2f}% BalAcc={bal_acc:.2f}%")
    return result


def main():
    log("=" * 70)
    log("STEP 6/7: Cross-Dataset Evaluation")
    log("=" * 70)

    log("Loading DeeCLIP model...")
    model = DeeCLIP(layer_indices=[1, 3, 5, 8, 10, 13, 15, 17, 19, 21, 22, 23]).to(device)
    state = torch.load("weights/deeclip_weight_complete_with_lora_5.pth", map_location=device)
    state = remap_checkpoint_keys(state)
    missing, unexpected = model.load_state_dict(state, strict=False)
    log(f"  Checkpoint loaded: {len(missing)} missing, {len(unexpected)} unexpected keys")
    model.eval()
    log("Model loaded successfully.")

    results = []

    # --- Dataset 1: Deepfake_eval ---
    log("\n[Dataset 1/3] Deepfake_eval")
    r = evaluate_dataset(
        model,
        real_dir="/data/saad/datasets/images/image_eval24/0_real",
        fake_dir="/data/saad/datasets/images/image_eval24/1_fake",
        dataset_name="Deepfake_eval",
    )
    results.append(r)

    # --- Dataset 2: ReWIND ---
    log("\n[Dataset 2/3] ReWIND")
    r = evaluate_dataset(
        model,
        real_dir="/data/saad/datasets/images/ancestree/ReWIND/0_real",
        fake_dir="/data/saad/datasets/images/ancestree/ReWIND/1_fake",
        dataset_name="ReWIND",
    )
    results.append(r)

    # --- Dataset 3: AIGI/TEST (per-subdataset) ---
    aigi_root = "/data/kutub/datasets/AIGI/TEST"
    subfolders = sorted([
        d for d in os.listdir(aigi_root)
        if os.path.isdir(os.path.join(aigi_root, d))
    ])
    log(f"\n[Dataset 3/3] AIGI/TEST ({len(subfolders)} subsets)")
    aigi_results = []
    for sub in subfolders:
        sub_path = os.path.join(aigi_root, sub)
        real_dir = os.path.join(sub_path, "0_real")
        fake_dir = os.path.join(sub_path, "1_fake")
        if os.path.isdir(real_dir) and os.path.isdir(fake_dir):
            r = evaluate_dataset(model, real_dir, fake_dir, f"AIGI/{sub}")
            aigi_results.append(r)
            results.append(r)

    # Aggregate AIGI
    if aigi_results:
        aigi_auc  = np.mean([r["auc"]  for r in aigi_results])
        aigi_acc  = np.mean([r["acc"]  for r in aigi_results])
        aigi_bal  = np.mean([r["bal_acc"] for r in aigi_results])
        aigi_real = np.mean([r["real_acc"] for r in aigi_results])
        aigi_fake = np.mean([r["fake_acc"] for r in aigi_results])
        log(f"\nAIGI/TEST MEAN: AUC={aigi_auc:.2f}% ACC={aigi_acc:.2f}% "
            f"RealAcc={aigi_real:.2f}% FakeAcc={aigi_fake:.2f}% BalAcc={aigi_bal:.2f}%")

    # Write results summary
    write_results_summary(results, aigi_results)
    log("\nEvaluation complete. See results_summary.txt")


def write_results_summary(results, aigi_results):
    lines = []
    lines.append("=" * 90)
    lines.append("                   DeeCLIP — Results Summary")
    lines.append(f"                   Generated: {datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    lines.append("=" * 90)

    lines.append("\n## Paper Reported Results (Generalization — Trained on ProGAN)\n")
    paper_table = """\
| Dataset        | mAcc (Paper) |
|----------------|-------------|
| MS COCO        | 97.83%      |
| Flickr         | 98.50%      |
| ControlNet     | 86.03%      |
| Dall3          | 69.33%      |
| DiffusionDB    | 71.10%      |
| IF             | 61.37%      |
| LaMA           | 63.07%      |
| LTE            | 99.97%      |
| SD2Inpaint     | 80.57%      |
| SDXL           | 62.60%      |
| SGXL           | 98.90%      |
| SD3            | 58.61%      |
| **Overall mAcc** | **78.99%** |
"""
    lines.append(paper_table)

    lines.append("\n## Cross-Dataset Evaluation Results\n")
    header = f"{'Dataset':<25} {'N_real':>7} {'N_fake':>7} {'AUC%':>8} {'ACC%':>8} {'AP%':>8} {'RealAcc%':>10} {'FakeAcc%':>10} {'BalAcc%':>9}"
    sep = "-" * len(header)
    lines.append(header)
    lines.append(sep)

    for r in results:
        line = (f"{r['dataset']:<25} {r['n_real']:>7} {r['n_fake']:>7} "
                f"{r['auc']:>8.2f} {r['acc']:>8.2f} {r['ap']:>8.2f} "
                f"{r['real_acc']:>10.2f} {r['fake_acc']:>10.2f} {r['bal_acc']:>9.2f}")
        lines.append(line)

    if aigi_results:
        lines.append(sep)
        aigi_auc  = np.mean([r["auc"]  for r in aigi_results])
        aigi_acc  = np.mean([r["acc"]  for r in aigi_results])
        aigi_ap   = np.mean([r["ap"]   for r in aigi_results])
        aigi_real = np.mean([r["real_acc"] for r in aigi_results])
        aigi_fake = np.mean([r["fake_acc"] for r in aigi_results])
        aigi_bal  = np.mean([r["bal_acc"]  for r in aigi_results])
        n_real_t  = sum(r["n_real"] for r in aigi_results)
        n_fake_t  = sum(r["n_fake"] for r in aigi_results)
        line = (f"{'AIGI/TEST (mean)':<25} {n_real_t:>7} {n_fake_t:>7} "
                f"{aigi_auc:>8.2f} {aigi_acc:>8.2f} {aigi_ap:>8.2f} "
                f"{aigi_real:>10.2f} {aigi_fake:>10.2f} {aigi_bal:>9.2f}")
        lines.append(line)

    lines.append("\n## Notes")
    lines.append("- Model: DeeCLIP with LoRA (weights/deeclip_weight_complete_with_lora_5.pth)")
    lines.append("- GPU: CUDA device 2 (NVIDIA H200 NVL)")
    lines.append("- AUC: Area Under ROC Curve (%)")
    lines.append("- ACC: Overall accuracy at threshold 0.5 (%)")
    lines.append("- AP: Average Precision (%)")
    lines.append("- RealAcc: Accuracy on real images only (%)")
    lines.append("- FakeAcc: Accuracy on fake images only (%)")
    lines.append("- BalAcc: Balanced accuracy = (RealAcc + FakeAcc) / 2 (%)")
    lines.append("=" * 90)

    text = "\n".join(lines)
    with open(RESULTS_FILE, "w") as f:
        f.write(text)
    print(f"\nResults written to {RESULTS_FILE}")


if __name__ == "__main__":
    main()
