"""Download and validate NLP assets on CPU, without starting any training."""

import argparse
import os

os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["HF_HUB_DISABLE_XET"] = "1"
os.environ["HF_HUB_DOWNLOAD_TIMEOUT"] = "120"
os.environ["HF_HUB_ETAG_TIMEOUT"] = "30"
import collections
import gc
import hashlib
import json
import time
import traceback
from pathlib import Path

REVISIONS = {
    "nyu-mll/glue": "bcdcba79d07bc864c1c254ccfcedcce55bcc9a8c",
    "fancyzhx/ag_news": "eb185aade064a813bc0b7f42de02595523103ca4",
    "stanfordnlp/imdb": "e6281661ce1c48d982bc483cf8a173c1bbeb5d31",
    "google-bert/bert-base-uncased": "86b5e0934494bd15c9632b12f734a8a67f723594",
    "distilbert/distilbert-base-uncased": "12040accade4e8a0f71eabdb258fecc2e7e948be",
    "FacebookAI/roberta-base": "e2da8e2f811d1448a5b465c236feacd80ffbac7b",
}

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument(
    "--output-dir",
    type=Path,
    default=Path(__file__).resolve().parents[1] / "results" / "nlp_preparation",
)
args = parser.parse_args()
BASE = args.output_dir.resolve()
BASE.mkdir(parents=True, exist_ok=True)
os.environ["HF_HOME"] = str(BASE / "hf_cache")
STATE = {
    "started_at": time.time(),
    "purpose": "CPU preparation only; no training",
    "state": "running",
    "assets": {},
    "errors": {},
}


def save():
    p = BASE / "prep_status.json"
    tmp = p.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(STATE, indent=2, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp, p)


def task(name, fn):
    STATE["current"] = name
    save()
    for attempt in range(2):
        try:
            result = fn()
            STATE["assets"][name] = result
            save()
            print("READY", name, flush=True)
            return result
        except Exception:
            error = traceback.format_exc()
            print(error, flush=True)
            if attempt == 0:
                time.sleep(5)
    STATE["errors"][name] = error
    save()
    return None


def dataset_asset(name, repo, subset=None):
    from datasets import load_dataset

    revision = REVISIONS[repo]
    ds = load_dataset(repo, subset, revision=revision, cache_dir=str(BASE / "dataset_cache"))
    output = BASE / "datasets" / name
    if not output.exists():
        ds.save_to_disk(str(output))
    splits = {}
    for split, data in ds.items():
        counts = collections.Counter(data["label"])
        splits[split] = {
            "rows": len(data),
            "columns": data.column_names,
            "labels": dict(counts),
            "fingerprint": data._fingerprint,
        }
    text = "sentence" if name == "sst2" else "text"
    sample = ds["train"].shuffle(seed=42).select(range(min(2000, len(ds["train"]))))[text]
    (BASE / f"{name}_length_sample.json").write_text(json.dumps(sample), encoding="utf-8")
    split = ds["train"].train_test_split(test_size=0.1, seed=42, stratify_by_column="label")
    # Persist independent validation indices, without touching the official held-out split.
    indices = {k: part._indices.column(0).to_pylist() for k, part in split.items()}
    (BASE / f"{name}_train_validation_indices.json").write_text(json.dumps(indices))
    return dict(
        repo=repo,
        revision=revision,
        path=str(output),
        text_column=text,
        splits=splits,
        proposed_holdout="validation" if name == "sst2" else "test",
        model_selection="10% stratified split from official train, seed 42",
    )


def model_asset(name, repo):
    import torch
    from huggingface_hub import snapshot_download
    from transformers import AutoModel, AutoTokenizer

    revision = REVISIONS[repo]
    path = snapshot_download(
        repo,
        revision=revision,
        allow_patterns=[
            "config.json",
            "tokenizer.json",
            "tokenizer_config.json",
            "special_tokens_map.json",
            "vocab.txt",
            "vocab.json",
            "merges.txt",
            "model.safetensors",
        ],
        max_workers=2,
    )
    torch.set_num_threads(2)
    tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True)
    model = AutoModel.from_pretrained(path, local_files_only=True).eval().to("cpu")
    batch = tokenizer(
        ["A short positive example.", "This is a negative example."],
        padding="max_length",
        truncation=True,
        max_length=32,
        return_tensors="pt",
    )
    with torch.no_grad():
        output = model(**batch).last_hidden_state
    assert output.shape[:2] == (2, 32) and torch.isfinite(output).all()
    config = model.config
    stats = {}
    for sample_file in BASE.glob("*_length_sample.json"):
        texts = json.loads(sample_file.read_text(encoding="utf-8"))
        lengths = [
            len(ids) for ids in tokenizer(texts, truncation=False, verbose=False)["input_ids"]
        ]
        ordered = sorted(lengths)
        stats[sample_file.name.split("_length")[0]] = dict(
            n=len(lengths),
            median=ordered[len(ordered) // 2],
            p95=ordered[min(len(ordered) - 1, int(len(ordered) * 0.95))],
            truncation_fraction={
                str(L): sum(n > L for n in lengths) / len(lengths) for L in [64, 128, 256]
            },
        )
    checksums = {}
    for file in Path(path).iterdir():
        if not file.is_file():
            continue
        h = hashlib.sha256()
        with file.open("rb") as f:
            for chunk in iter(lambda: f.read(4 * 1024 * 1024), b""):
                h.update(chunk)
        checksums[file.name] = dict(bytes=file.stat().st_size, sha256=h.hexdigest())
    result = dict(
        repo=repo,
        revision=revision,
        path=path,
        model_type=config.model_type,
        hidden_size=getattr(config, "hidden_size", getattr(config, "dim", None)),
        layers=getattr(config, "num_hidden_layers", getattr(config, "n_layers", None)),
        parameters=sum(p.numel() for p in model.parameters()),
        cpu_output_shape=list(output.shape),
        token_lengths=stats,
        files=checksums,
        training_adapter_ready=True,
    )
    del model, output
    gc.collect()
    return result


if __name__ == "__main__":
    save()
    for name, repo, subset in [
        ("sst2", "nyu-mll/glue", "sst2"),
        ("ag_news", "fancyzhx/ag_news", None),
        ("imdb", "stanfordnlp/imdb", None),
    ]:
        task("dataset_" + name, lambda n=name, r=repo, s=subset: dataset_asset(n, r, s))
    for name, repo in [
        ("bert_base", "google-bert/bert-base-uncased"),
        ("distilbert", "distilbert/distilbert-base-uncased"),
        ("roberta", "FacebookAI/roberta-base"),
    ]:
        task("model_" + name, lambda n=name, r=repo: model_asset(n, r))
    STATE.update(
        state="ready" if not STATE["errors"] else "partial_failure",
        current=None,
        finished_at=time.time(),
    )
    save()
    if STATE["errors"]:
        raise SystemExit("Asset preparation failed. Inspect prep_status.json.")
