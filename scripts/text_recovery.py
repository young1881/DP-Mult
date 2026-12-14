"""Offline SST-2 token recovery from fixed sixth-epoch BERT releases."""

import argparse
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts import nlp_batch as batch


def paired_prediction(y, x_pairs, y_pairs):
    # Dual ridge avoids a 49152 x 49152 matrix.
    a = y_pairs - y_pairs.mean(0)
    gram = a @ a.T
    gram.diagonal().add_(gram.diagonal().mean() * 0.001 + 1e-8)
    weights = torch.linalg.solve(gram, a @ (y - y_pairs.mean(0)).T)
    return weights.T @ (x_pairs - x_pairs.mean(0)) + x_pairs.mean(0)


def hits(top, ids, valid):
    correct = top.eq(ids.unsqueeze(-1))
    usable = valid.any(1)
    return dict(
        tokens=int(valid.sum()),
        sentences=int(usable.sum()),
        top1=correct[..., 0][valid].float().mean().item(),
        top5=correct.any(-1)[valid].float().mean().item(),
        exact=(correct[..., 0] | ~valid).all(1)[usable].float().mean().item(),
    )


def decode(pred, embeddings, valid, excluded, centered=False):
    # Public vocabulary, absolute positions and token type 0 are known.
    words = embeddings.word_embeddings.weight + embeddings.token_type_embeddings.weight[0]
    top = torch.zeros((*valid.shape, 5), dtype=torch.long, device=valid.device)
    for pos in range(valid.size(1)):
        mask = valid[:, pos]
        if not mask.any():
            continue
        dictionary = embeddings.LayerNorm(words + embeddings.position_embeddings.weight[pos])
        if centered:
            dictionary = dictionary - dictionary.mean(0)
        scores = F.normalize(pred[mask, pos]) @ F.normalize(dictionary).T
        scores[:, excluded] = -torch.inf
        top[mask, pos] = scores.topk(5, dim=1).indices
    return top


@torch.no_grad()
def run(root, prep, out):
    from transformers import AutoModel, AutoTokenizer

    from dpmult.language.extended import project_embedding_sphere

    torch.set_num_threads(4)
    torch.manual_seed(86123)
    torch.backends.cuda.matmul.allow_tf32 = False
    path = batch.read(prep / "prep_status.json")["assets"]["model_bert_base"]["path"]
    tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True)
    emb = AutoModel.from_pretrained(path, local_files_only=True).embeddings.eval().cuda()
    data = torch.load(root / "tokenized/sst2_bert_64.pt", map_location="cpu", weights_only=True)
    test = data["evaluation"]["input_ids"]
    train = data["train"]["input_ids"]
    seen = {tuple(t) for t in test.tolist()}
    indices = []
    for i in torch.randperm(len(train), generator=torch.Generator().manual_seed(86123)).tolist():
        key = tuple(train[i].tolist())
        if key not in seen:
            seen.add(key)
            indices.append(i)
        if len(indices) == 8192:
            break
    assert len(indices) == 8192 and len(test) == 872
    ids = test.cuda()
    valid = data["evaluation"]["attention_mask"].cuda().bool()
    for special in tokenizer.all_special_ids:
        valid &= ids != special
    batch.save(
        out / "split.json",
        dict(
            train_indices=indices,
            pairs=4096,
            unpaired=4096,
            evaluation="official validation",
            excluded=tokenizer.all_special_ids,
        ),
    )
    rows = []
    for cell in batch.grid():
        if cell["stage"] != "core" or cell["seed"] != 0 or cell["epsilon"] not in (None, 1000):
            continue
        result = batch.read(root / "runs" / cell["id"] / "result.json")
        saved = torch.load(
            root / "models" / (cell["id"] + ".pt"), map_location="cpu", weights_only=True
        )
        assert saved["config"]["projection"] == "sphere" and saved["config"]["id"] == cell["id"]
        assert len(result["rows"]) == 6 and saved["radius"] == result["radius"]
        state = saved["model"]
        for key, tensor in emb.state_dict().items():
            torch.testing.assert_close(tensor.cpu(), state["embeddings." + key], rtol=0, atol=0)
        method = cell["method"]
        x = torch.cat(
            [
                project_embedding_sphere(emb(t.cuda()), saved["radius"]).flatten(1)
                for t in torch.cat([train[indices], test]).split(128)
            ]
        )
        if method == "Add-Gauss":
            y = x + result["sigma"] * torch.randn_like(x)
        elif method == "Clean":
            y = x
        else:
            delta = torch.sparse_coo_tensor(
                state["obfuscator._delta_indices"],
                state["obfuscator._delta_values"],
                (49152, 49152),
            )
            csr = delta.cuda().t().coalesce().to_sparse_csr()
            y = torch.cat([v + torch.sparse.mm(csr, v.T).T for v in x.split(128)])
        target, observed = x[8192:], y[8192:]

        def score(name, pred, k=0, centered=False):
            top = decode(
                pred.view(len(test), 64, 768), emb, valid, tokenizer.all_special_ids, centered
            )
            metrics = hits(top, ids, valid)
            if not centered:
                metrics.update(
                    cosine=F.cosine_similarity(pred, target).mean().item(),
                    nmse=float((pred - target).square().sum() / target.square().sum()),
                )
            rows.append(dict(cell=cell["id"], method=method, attack=name, k=k, **metrics))
            batch.save(out / "metrics.json", rows)
            print(rows[-1], flush=True)
            return metrics

        raw = score("direct", observed)
        if method == "Clean":
            if raw["top1"] < 0.999:
                raise RuntimeError("Clean vocabulary decoding failed")
            continue
        std, mean = torch.std_mean(y[4096:8192], dim=0)
        score(
            "y_only_diagonal_whitening_n4096",
            (observed - mean) / std.clamp_min(1e-6),
            centered=True,
        )
        for k in (32, 128, 512, 2048, 4096):
            score("paired_ridge", paired_prediction(observed, x[:k], y[:k]), k)
    if len(rows) != 22:
        raise RuntimeError("Incomplete text recovery grid")
    batch.save(out / "result.json", dict(seed=0, epsilon=1000, density=0.001, rows=rows))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("batch", "prep", "out"):
        parser.add_argument("--" + name, required=True, type=Path)
    args = parser.parse_args()
    run(args.batch, args.prep, args.out)
