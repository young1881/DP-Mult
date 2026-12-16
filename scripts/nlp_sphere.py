"""Linux single-GPU sphere queue. Use a dedicated DPMULT_NLP_BATCH with archived radii."""

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import nlp_batch as b


def benchmark():
    import tempfile

    measurements = []
    for n in range(1, 5):
        with tempfile.TemporaryDirectory() as barrier:
            cells = [
                dict(
                    b.grid()[3],
                    projection="sphere",
                    id=f"bench_{n}_{i}",
                    barrier=barrier,
                    parallel=n,
                    probe_size=4096,
                )
                for i in range(n)
            ]
            processes = [subprocess.Popen(command(c) + ["--probe"]) for c in cells]
            if any([p.wait() for p in processes]):
                raise RuntimeError(f"failed probe at {n} workers")
            results = [b.read(b.ROOT / "probes" / c["id"] / "result.json") for c in cells]
            seconds = max(r["started_at"] + r["rows"][0]["train_seconds"] for r in results) - min(
                r["started_at"] for r in results
            )
            measurements.append(
                dict(
                    parallel=n,
                    samples_per_second=4096 * n / seconds,
                    sum_reserved_mib=sum(r["peak_reserved_mib"] for r in results),
                )
            )
            b.save(b.ROOT / "benchmark.json", measurements)
            print(measurements[-1], flush=True)


def command(cell):
    return [sys.executable, "-u", b.__file__, "--cell", json.dumps(cell)]


def run(args, lock):
    root = b.ROOT
    grid = b.grid()
    if len({x["id"] for x in grid}) != 198 or (
        args.original
        and [dict(x, projection="sphere") for x in grid] != b.read(args.original)["cells"]
    ):
        raise ValueError("grid differs from archived run")
    cells = [dict(x, projection="sphere") for x in grid]
    manifest = root / "manifest.json"
    if manifest.exists() and b.read(manifest)["cells"] != cells:
        raise ValueError("different experiment in output directory")
    if args.benchmark:
        benchmark()
        return
    pending = []
    for cell in cells:
        result = b.read(root / "runs" / cell["id"] / "result.json")
        if not result:
            pending.append(cell)
        elif result["cell"] != cell or len(result["rows"]) != 6:
            raise ValueError(cell["id"])
    b.save(
        manifest,
        dict(
            cells=cells,
            projection="entire padded embedding including clean baseline",
            selection="fixed final epoch 6",
            workers=args.jobs,
        ),
    )
    active, failed, retries = {}, [], set()
    status = dict(
        total=len(cells),
        completed=len(cells) - len(pending),
        failed=failed,
        started_at=b.read(root / "status.json", {}).get("started_at", time.time()),
    )

    def limit(c):
        if c["id"] in retries or c["density"] >= 0.1:
            return 1
        if c["length"] > 64 or c["density"] >= 0.01 or c["family"] == "textcnn":
            return min(2, args.jobs)
        return args.jobs

    b.summarize()
    while True:
        for name, (p, cell) in list(active.items()):
            if p.poll() is None:
                continue
            del active[name]
            result = b.read(root / "runs" / name / "result.json")
            if result and result["cell"] == cell and len(result["rows"]) == 6:
                status["completed"] += 1
                b.summarize()
            elif name not in retries:
                retries.add(name)
                pending.insert(0, cell)
            else:
                failed.append(name)
            print(time.ctime(), name, p.returncode, status["completed"], flush=True)
        while pending and len(active) < min(
            [limit(pending[0])] + [limit(c) for _, c in active.values()]
        ):
            cell = pending.pop(0)
            name = cell["id"]
            folder = root / "runs" / name
            folder.mkdir(exist_ok=True, parents=True)
            with (folder / f"{time.time_ns()}.log").open("w") as log:
                p = subprocess.Popen(
                    command(cell), stdout=log, stderr=subprocess.STDOUT, pass_fds=(lock.fileno(),)
                )
            active[name] = (p, cell)
            print(time.ctime(), "start", name, p.pid, flush=True)
        status.update(
            updated_at=time.time(),
            active=list(active),
            retries=sorted(retries),
            state="running" if active else ("error" if failed else "completed"),
        )
        b.save(root / "status.json", status)
        if not active:
            b.bundle()
            return int(bool(failed))
        time.sleep(3)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--original", type=Path)
    parser.add_argument("--jobs", type=int, choices=range(1, 5), default=2)
    parser.add_argument("--benchmark", action="store_true")
    args = parser.parse_args()
    if "DPMULT_NLP_BATCH" not in os.environ:
        parser.error("set DPMULT_NLP_BATCH to a separate sphere directory")
    import fcntl

    b.ROOT.mkdir(parents=True, exist_ok=True)
    with (b.ROOT / "queue.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        sys.exit(run(args, lock))
