#!/usr/bin/env python3
"""Offline AG News Tiny-12 exact 12-token reconstruction (Section 6.4, Table 2).

Evaluates exact full-window recovery (all 12 WordPiece tokens in exact order)
across 7,590 distinct AG News test windows and 3 seeds:
- Direct cosine decoding across epsilon in {100, 500, 1000, 5000, 10000, 15000}
  (eps_chi in {50, 250, 500, 2500, 5000, 7500})
- Covariance-shrunk whitening (10%, n=4,096) at eps_chi = 500
- Unpaired 1,536-dim Gaussian OT (4,096 releases & 4,096 public windows) at eps_chi = 500
- Known-pair ridge regression (k in {32, 128, 512, 1024}) at eps_chi = 500
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

SEEDS = (0, 1, 2)
DIRECT_EPSILONS = (100, 500, 1000, 5000, 10000, 15000)
PAIRED_COUNTS = (32, 128, 512, 1024)
UNPAIRED_N = 4096
PUBLIC_N = 4096


def evaluate_text_recovery(
    language_dir: Path,
    out_dir: Path,
    *,
    device_name: str = "cuda",
    local_files_only: bool = False,
) -> list[dict]:
    import torch
    from transformers import BertModel

    from dpmult.attacks.recovery import (
        decode_token_windows,
        gaussian_transport,
        paired_inverse,
        score_token_windows,
        y_only_whitening,
    )
    from dpmult.language.data import prepare_text_splits
    from dpmult.language.models import get_text_task
    from dpmult.utils import save_json

    device = torch.device(
        "cpu" if device_name == "cuda" and not torch.cuda.is_available() else device_name
    )
    spec = get_text_task("ag_tiny12")
    splits = prepare_text_splits(spec, device=device, local_files_only=local_files_only)
    assert splits.test_ids is not None

    # Deduplicate test windows to obtain distinct 12-token targets.
    seen: set[bytes] = set()
    uniq_idx: list[int] = []
    test_np = splits.test_ids.numpy()
    for i in range(len(test_np)):
        key = test_np[i].tobytes()
        if key not in seen:
            seen.add(key)
            uniq_idx.append(i)
    target_x = splits.test_x[uniq_idx].to(device)
    truth_ids = splits.test_ids[uniq_idx]

    # Disjoint training partitions for unpaired releases, public prior, and known pairs.
    rng = np.random.default_rng(42)
    perm = rng.permutation(len(splits.train_x))
    public_x = splits.train_x[perm[:PUBLIC_N]].to(device)
    unpaired_x = splits.train_x[perm[PUBLIC_N : PUBLIC_N + UNPAIRED_N]].to(device)
    paired_x = splits.train_x[
        perm[PUBLIC_N + UNPAIRED_N : PUBLIC_N + UNPAIRED_N + max(PAIRED_COUNTS)]
    ].to(device)

    emb = (
        BertModel.from_pretrained(spec.embedding_model, local_files_only=local_files_only)
        .embeddings.to(device)
        .eval()
    )

    records: list[dict] = []
    for seed in SEEDS:
        for eps in DIRECT_EPSILONS:
            ckpt = (
                language_dir
                / f"ag_tiny12_DP-Mult_eps{eps}_seed{seed}"
                / "checkpoint_final.pt"
            )
            w = torch.load(ckpt, map_location="cpu", weights_only=False)["W"].to(device)
            with torch.no_grad():
                target_y = target_x @ w

            top = decode_token_windows(target_y, emb, spec.seq_len, spec.hidden_dim)
            records.append(
                {
                    "seed": seed,
                    "epsilon": eps,
                    "epsilon_chi": eps / 2.0,
                    "method": "direct",
                    "paired_n": 0,
                    **score_token_windows(top, truth_ids),
                }
            )

            if eps != 1000:
                continue

            with torch.no_grad():
                unpaired_y = unpaired_x @ w
                paired_y = paired_x @ w

            b, c, _ = y_only_whitening(unpaired_y.double(), radius=1.0, shrinkage=0.1)
            pred = (target_y.double() @ b + c).float()
            top = decode_token_windows(pred, emb, spec.seq_len, spec.hidden_dim)
            records.append(
                {
                    "seed": seed,
                    "epsilon": eps,
                    "epsilon_chi": eps / 2.0,
                    "method": "white_full",
                    "paired_n": 0,
                    **score_token_windows(top, truth_ids),
                }
            )

            b, c = gaussian_transport(unpaired_y.double(), public_x.double())
            pred = (target_y.double() @ b + c).float()
            top = decode_token_windows(pred, emb, spec.seq_len, spec.hidden_dim)
            records.append(
                {
                    "seed": seed,
                    "epsilon": eps,
                    "epsilon_chi": eps / 2.0,
                    "method": "ot_full",
                    "paired_n": 0,
                    **score_token_windows(top, truth_ids),
                }
            )

            for k in PAIRED_COUNTS:
                b, c, _ = paired_inverse(
                    paired_y[:k].double(),
                    paired_x[:k].double(),
                    alphas=(1e-6, 1e-4, 1e-2, 1.0, 100.0),
                )
                pred = (target_y.double() @ b + c).float()
                top = decode_token_windows(pred, emb, spec.seq_len, spec.hidden_dim)
                records.append(
                    {
                        "seed": seed,
                        "epsilon": eps,
                        "epsilon_chi": eps / 2.0,
                        "method": "ridge",
                        "paired_n": k,
                        **score_token_windows(top, truth_ids),
                    }
                )

    save_json(out_dir / "text_recovery_results.json", {"records": records})
    return records


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--language-dir", type=Path, default=ROOT / "results" / "language_suite")
    parser.add_argument("--out-dir", type=Path, default=ROOT / "results" / "text_recovery")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--local-files-only", action="store_true")
    parser.add_argument(
        "--check-grid", action="store_true", help="Print evaluation protocol and exit"
    )
    args = parser.parse_args(argv)

    if args.check_grid:
        print(
            json.dumps(
                {
                    "task": "ag_tiny12",
                    "seeds": list(SEEDS),
                    "direct_epsilons": list(DIRECT_EPSILONS),
                    "full_suite_epsilon": 1000,
                    "unpaired_n": UNPAIRED_N,
                    "public_n": PUBLIC_N,
                    "paired_k": list(PAIRED_COUNTS),
                },
                indent=2,
            )
        )
        return

    records = evaluate_text_recovery(
        args.language_dir,
        args.out_dir,
        device_name=args.device,
        local_files_only=args.local_files_only,
    )
    print(f"Completed AG News Tiny-12 text recovery ({len(records)} evaluations)")


if __name__ == "__main__":
    main()
