import os
import sys
from pathlib import Path

import torch
from torch.utils.data import DataLoader, TensorDataset

source = Path(__file__).resolve().parents[1]
root = Path(os.environ.get("DPMULT_EUROSAT_DIR", source / "results/eurosat")).resolve()
root.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(source))
import hashlib

from dpmult.vision.data import compute_average_l2_norm
from dpmult.vision.loop import normalization_tensors

torch.set_num_threads(4)
assert (
    hashlib.md5((root / "EuroSAT.zip").read_bytes()).hexdigest()
    == "c8fa014336c82ac7804f0398fcb19387"
)
import io
import zipfile

from PIL import Image

from dpmult.vision.data import (
    _make_transform,
    _random_train_test_split,
    get_dataset_spec,
)


class ArchiveDataset(torch.utils.data.Dataset):
    def __init__(self):
        self.z = zipfile.ZipFile(root / "EuroSAT.zip")
        self.names = sorted(n for n in self.z.namelist() if n.endswith(".jpg"))
        self.classes = sorted(set(n.split("/")[1] for n in self.names))
        self.transform = _make_transform("eurosat", get_dataset_spec("eurosat"), True, "basic")

    def __len__(self):
        return len(self.names)

    def __getitem__(self, i):
        name = self.names[i]
        with Image.open(io.BytesIO(self.z.read(name))) as img:
            return self.transform(img.convert("RGB")), self.classes.index(name.split("/")[1])


train, test = _random_train_test_split(ArchiveDataset(), train_ratio=0.8, split_seed=42)

assert len(train) == 21600 and len(test) == 5400 and not (set(train.indices) & set(test.indices))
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
