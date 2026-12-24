"""Dataset loading and patient-level train/validation split."""
import re
from pathlib import Path

from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms

CLASSES = ["NORMAL", "PNEUMONIA"]
MEAN, STD = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]


def patient_id(path: Path) -> str:
    """Best-effort patient ID from the Kaggle filename conventions."""
    name = path.stem
    m = re.match(r"(person\d+)_", name)          # person12_bacteria_34
    if m:
        return m.group(1)
    m = re.match(r"(?:NORMAL2-)?(IM-\d+)", name)  # IM-0115-0001, NORMAL2-IM-0115-0001
    if m:
        prefix = "N2-" if name.startswith("NORMAL2") else ""
        return prefix + m.group(1)
    return name


def list_images(folders):
    """Return [(path, label)] from folders that contain NORMAL/ and PNEUMONIA/."""
    items = []
    for folder in folders:
        for label, cls in enumerate(CLASSES):
            for p in sorted(Path(folder, cls).glob("*")):
                if p.suffix.lower() in {".jpg", ".jpeg", ".png"}:
                    items.append((p, label))
    return items


def split_by_patient(items, val_fraction=0.15, seed=42):
    """Split so that no patient appears in both train and validation."""
    from sklearn.model_selection import StratifiedGroupKFold

    labels = [y for _, y in items]
    groups = [patient_id(p) for p, _ in items]
    folds = StratifiedGroupKFold(n_splits=round(1 / val_fraction), shuffle=True, random_state=seed)
    train_idx, val_idx = next(folds.split(items, labels, groups))
    return [items[i] for i in train_idx], [items[i] for i in val_idx]


def build_transform(train=False):
    steps = [transforms.Resize((224, 224))]
    if train:
        steps += [
            transforms.RandomAffine(degrees=7, translate=(0.05, 0.05), scale=(0.95, 1.05)),
            transforms.ColorJitter(brightness=0.15, contrast=0.15),
        ]
    steps += [transforms.ToTensor(), transforms.Normalize(MEAN, STD)]
    return transforms.Compose(steps)


class XrayDataset(Dataset):
    def __init__(self, items, train=False):
        self.items = items
        self.transform = build_transform(train)

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        path, label = self.items[i]
        with Image.open(path) as img:
            return self.transform(img.convert("RGB")), label
