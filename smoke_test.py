import os
import sys
import torch
import torch.nn as nn
from pathlib import Path

# Ensure project root is importable
PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT))
os.environ["PYTHONIOENCODING"] = "utf-8"
if sys.platform == "win32":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

from src.model import LivenessResNet
from src.augmentation import get_transforms_by_mode
from src.train import scan_data_dir, LivenessSubset

def run_real_smoke_test(data_dir):
    print("=" * 60)
    print("  PHASE 3: REAL DATA SMOKE TEST")
    print("  DataLoader -> Model -> Loss -> Backward pass")
    print("=" * 60)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"  Device:       {device}")

    # Build model & loss & optimizer
    model = LivenessResNet(pretrained=True).to(device)
    criterion = nn.BCELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

    print(f"  Model params: {sum(p.numel() for p in model.parameters()):,}")

    # Scan exact data
    samples = scan_data_dir(data_dir)
    if not samples:
        print(f"  [Error] No actual data found in {data_dir}/{{live,spoof}}/")
        return False

    print(f"  Data loaded:  {len(samples)} total samples found in {data_dir}")

    # Build Dataloader
    transform = get_transforms_by_mode("combined", img_size=224)
    dataset = LivenessSubset(samples, transform)
    loader = torch.utils.data.DataLoader(
        dataset, batch_size=8, shuffle=True, num_workers=0, drop_last=False
    )

    model.train()
    for iteration, (images, labels) in enumerate(loader):
        if iteration >= 2:
            break

        images = images.to(device)
        labels = labels.float().to(device)

        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

        has_nan = torch.isnan(loss).item()

        print(f"\n  Iteration {iteration + 1}/2:")
        print(f"    Batch shape:  {list(images.shape)}")
        print(f"    Labels:       {labels.cpu().tolist()}")
        print(f"    Loss value:   {loss.item():.6f}")
        print(f"    Loss is NaN:  {has_nan}")

        assert not has_nan, "FAIL: Loss is NaN!"
        assert images.shape[1:] == (3, 224, 224), f"FAIL: Wrong shape {images.shape}"

    print()
    print("=" * 60)
    print("  [PASS] Full pipeline works perfectly with actual data.")
    print("=" * 60)
    return True

if __name__ == "__main__":
    data_dir = PROJECT_ROOT / "dataset" / "train"
    run_real_smoke_test(data_dir)
