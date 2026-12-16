"""Prepare the cached EuroSAT 80/20 split, resized tensors, and training radius."""

import argparse
import hashlib
import io
import os
import sys
import zipfile
from pathlib import Path

import torch
from PIL import Image
from torch.utils.data import DataLoader, TensorDataset

SOURCE = Path(__file__).resolve().parents[1]
if str(SOURCE) not in sys.path:
    sys.path.insert(0, str(SOURCE))

from dpmult.vision.data import (  # noqa: E402
    _make_transform,
    _random_train_test_split,
    compute_average_l2_norm,
    get_dataset_spec,
)
from dpmult.vision.loop import normalization_tensors  # noqa: E402

EUROSAT_MD5 = "c8fa014336c82ac7804f0398fcb19387"


class ArchiveDataset(torch.utils.data.Dataset):
    def __init__(self, archive_path: Path):
        self.z = zipfile.ZipFile(archive_path)
        self.names = sorted(n for n in self.z.namelist() if n.endswith(".jpg"))
        self.classes = sorted(set(n.split("/")[1] for n in self.names))
        self.transform = _make_transform("eurosat", get_dataset_spec("eurosat"), True, "basic")

    def __len__(self):
        return len(self.names)

    def __getitem__(self, i):
        name = self.names[i]
        with Image.open(io.BytesIO(self.z.read(name))) as img:
            return self.transform(img.convert("RGB")), self.classes.index(name.split("/")[1])


def prepare(root: Path) -> None:
    root.mkdir(parents=True, exist_ok=True)
    archive = root / "EuroSAT.zip"
    if not archive.exists():
        raise FileNotFoundError(
            f"Expected official EuroSAT archive at {archive}. "
            "Place EuroSAT.zip there or pass --dir / set DPMULT_EUROSAT_DIR."
        )
    torch.set_num_threads(4)
    digest = hashlib.md5(archive.read_bytes()).hexdigest()
    assert digest == EUROSAT_MD5, f"Unexpected EuroSAT.zip MD5: {digest}"

    train, test = _random_train_test_split(ArchiveDataset(archive), train_ratio=0.8, split_seed=42)
    assert (
        len(train) == 21600 and len(test) == 5400 and not (set(train.indices) & set(test.indices))
    )
    print("validated split", len(train), len(test), flush=True)

    data = {}
    for name, ds in [("train", train), ("test", test)]:
        batches = list(DataLoader(ds, batch_size=512, num_workers=0))
        data[name] = tuple(torch.cat(v) for v in zip(*batches))
        data[name + "_indices"] = torch.tensor(ds.indices)
        print(name, data[name][0].shape, flush=True)

    mean, std = normalization_tensors("imagenet", 3)
    radius = compute_average_l2_norm(
        TensorDataset(*data["train"]), normalize_mean=mean, normalize_std=std
    )
    print("mean norm", radius, flush=True)
    assert abs(radius - 40.665929) < 0.001
    data["radius"] = radius
    torch.save(data, root / "images.tmp")
    (root / "images.tmp").replace(root / "images.pt")


def main() -> None:
    default_root = Path(os.environ.get("DPMULT_EUROSAT_DIR", SOURCE / "results/eurosat")).resolve()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dir",
        type=Path,
        default=default_root,
        help="directory containing EuroSAT.zip (default: $DPMULT_EUROSAT_DIR or results/eurosat)",
    )
    args = parser.parse_args()
    prepare(args.dir.resolve())


if __name__ == "__main__":
    main()
