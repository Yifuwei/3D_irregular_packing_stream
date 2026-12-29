"""Serial 24-pose CUDA ablation study. Restart to resume completed trials."""
import csv
import gc
import hashlib
import json
from itertools import combinations_with_replacement, product
import os
from pathlib import Path
import time
import traceback
from unittest.mock import patch

import numpy as np
import code_launcher as launcher
import function_lib as lib

ROOT = Path(__file__).resolve().parent
OUT = ROOT.parent / "result" / "nfv_study_B"
POSE_COUNT = 24


def kick_threshold(n):
    # Use the same failure threshold in both absolute-orientation batches.
    return ((n + 1) // 2) * 24


def study_poses():
    options, labels = lib.orientation_options()
    if POSE_COUNT == 10:
        options = (options[0], list("xyz"))
        labels = [label for label in labels if len(label.split("_")[0]) == 1]
    assert len(labels) == POSE_COUNT
    return options, labels
SEEDS = [13, 3, 7, 19, 53]
DATA = ["Merged1_normal", "engine", "chess", "shapesnew", "liu",
        *[f"Merged{i}_normal" for i in range(2, 6)],
        *[f"st04_Example{i}_normal" for i in range(2, 6)], "st05_e2", "St_05_Example3_normal"]


class StudyPool(lib.NFV_POOL):
    def __init__(self, method):
        super().__init__()
        self.method = method
        self.evictions = self.peak = self.size = self.calls = 0
        self.gpu_s = self.lookup_s = self.merge_s = 0.0
        self.hits = dict(exact=0, mirror=0, rotated=0, rotated_reverse=0)
        self.sources = {}

    def key_check(self, key):
        start = time.perf_counter()
        try:
            if self.method == 4:
                result = super().key_check(key)
                if result["nfv_type"] == "have_nfv":
                    a, u, b, v = key
                    rel, inv, *_ = self._frames(u, v)
                    source = self.sources.get((a, b, rel))
                    if source is not None:
                        kind = "exact" if source == key else "rotated"
                    else:
                        source = self.sources[b, a, inv]
                        kind = "mirror" if source == key[2:] + key[:2] else "rotated_reverse"
                    self.hits[kind] += 1
                return result
            if self.method >= 2:
                mask = self.nfv_pool.get(key)
                if mask is None and self.method == 3:
                    mask = self.nfv_pool.get(key[2:] + key[:2])
                    if mask is not None:
                        mask = np.flip(mask)
                        self.hits["mirror"] += 1
                elif mask is not None:
                    self.hits["exact"] += 1
                if mask is not None:
                    return {"nfv_type": "have_nfv", "nfv_array": mask}
            return {"nfv_type": "no_nfv"}
        finally:
            self.lookup_s += time.perf_counter() - start

    def store_nfv(self, key, mask):
        if self.method == 1:
            return
        if len(self.nfv_pool) >= self.max_size:
            first = next(iter(self.nfv_pool))
            self.sources.pop(first, None)
            self.size -= self.nfv_pool.pop(first).nbytes
            self.evictions += 1
        if self.method == 4:
            super().store_nfv(key, mask)
            a, u, b, v = key
            self.sources[a, b, self._frames(u, v)[0]] = key
        else:
            self.nfv_pool[key] = mask
        self.size += mask.nbytes
        self.peak = max(self.peak, self.size)


def plan():
    for seed in SEEDS:
        for methods in ((0, 4), (2, 3)):
            for name in DATA:
                for alg in ("fixed_CA", "ILS"):
                    for m in methods if SEEDS.index(seed) % 2 == 0 else reversed(methods):
                        yield name, 1, seed, alg, m
        for name, scales in (("chess", range(2, 11)), ("shapesnew", [20])):
            for scale in scales:
                for alg in ("fixed_CA", "ILS"):
                    for m in (0, 4) if SEEDS.index(seed) % 2 == 0 else (4, 0):
                        yield name, scale, seed, alg, m


def validate_real(name):
    """Check each type pair once per dataset, outside the timed trials."""
    folder = OUT / "validation" / name
    folder.mkdir(parents=True, exist_ok=True)
    _, _, _, _, objects = launcher.load_instance(f"{name}_seq13_cube_999999_1")
    _, labels = study_poses()
    poses = {}
    for obj in objects:
        key = obj["piece_type"]
        if key in poses:
            continue
        crop = obj["array"][tuple(slice(0, int(n)) for n in obj["aabb"])]
        poses[key] = []
        for label in labels:
            axis, d = label.split("_")
            poses[key].append(dict(obj, orientation=label, array=lib.rotate_voxel(crop, int(d), axis)))
    for a, b in combinations_with_replacement(poses, 2):
        target = folder / f"{a}_{b}.json"
        if target.exists():
            continue
        pool = lib.NFV_POOL()
        for fixed, moving in product(poses[a], poses[b]):
            direct = pool.pre_get_nfv_gpu(fixed, moving)
            mask = pool.retrieve_nfv(fixed, moving)
            reverse = pool.retrieve_nfv(moving, fixed)
            if not np.array_equal(mask, direct) or not np.array_equal(reverse, np.flip(direct)):
                raise ValueError((name, a, b, fixed["orientation"], moving["orientation"]))
        if pool.val_nfv_cal > 24 or (a != b and pool.val_nfv_cal != 24):
            raise ValueError((name, a, b, pool.val_nfv_cal))
        tmp = target.with_suffix(".tmp")
        tmp.write_text(json.dumps(dict(pairs=len(labels)**2, reverse=len(labels)**2, misses=pool.val_nfv_cal, errors=0)))
        tmp.replace(target)


def run(job, warm=False, search_limit_s=None, hybrid=False):
    name, scale, seed, alg, method = job
    np.random.seed(seed)
    shape, size, radio, rho, parts = launcher.load_instance(f"{name}_seq{seed}_cube_999999_1")
    if warm:
        parts = parts[:2]
    objects = [dict(p) for _ in range(scale) for p in parts]
    budget = (1000 if scale == 20 else 100) if alg == "ILS" else 0
    if search_limit_s is not None and not hybrid:
        budget = None
    pool = StudyPool(method)
    options, labels = study_poses()
    strategy, selection = launcher.best_ca_parameters(shape)
    gpu, merge = lib.get_nfv_gpu, lib.insert_add
    stats = {}
    history = []
    ls = kicks = 0
    best = float("inf")
    start = time.perf_counter()

    def timed_gpu(*args):
        t = time.perf_counter()
        result = gpu(*args)
        pool.gpu_s += time.perf_counter() - t
        pool.calls += 1
        return result

    def timed_merge(*args):
        t = time.perf_counter()
        result = merge(*args)
        pool.merge_s += time.perf_counter() - t
        return result

    def observe(kind, state):
        nonlocal ls, kicks, best
        ls += kind == "ls"
        kicks += kind == "kick"
        volumes = [sum(p["volume"] for p in group) for group in state[0]]
        if len(volumes) > 1:
            volumes.remove(min(volumes))
        best = min(best, len(state[0]) - sum(volumes) / (len(volumes) * size[0] * size[1] * size[2]))
        if kind == "construction" or (kind == "ls" and ls % 10 == 0):
            history.append(dict(ls=ls, kicks=kicks, elapsed=time.perf_counter()-start,
                                queries=pool.all_nfv_cal, hits=pool.rep_nfv_cal, calls=pool.calls,
                                entries=len(pool.nfv_pool), bytes=pool.size, evictions=pool.evictions,
                                merge_s=pool.merge_s, bins=len(state[0]), best_objective=best))

    with patch.object(lib, "get_nfv_gpu", timed_gpu), patch.object(lib, "insert_add", timed_merge):
        result = launcher.improved_ILS(
            objects, pool, lib.IFV_POOL(), radio, rho, options, options, labels,
            "SCH", "bounding_box", selection, False, strategy, None, alg, size, shape,
            kick_trigger_time=kick_threshold(len(objects)), flag_NFV_POOL=method != 0, ls_limit=budget,
            run_stats=stats, packing_observer=observe, search_limit_s=search_limit_s)
    if ls != stats["ls"] or kicks != stats["kicks"]:
        raise RuntimeError("Controller and observer counts disagree")
    layout = [[(int(i), str(p["orientation"]), list(map(int, p["translation"])))
               for i, p in zip(ids, group)] for ids, group in zip(result[9], result[6])]
    signature = hashlib.sha256(json.dumps(layout).encode()).hexdigest()
    stats.update(dataset=name, scale=scale, seed=seed, algorithm=alg, method=f"M{method}",
                 n=len(objects), types=len({p["piece_type"] for p in objects}),
                 budget=budget, complete=ls == budget, total_s=result[-1], bins=int(result[0]),
                 u_star=float(result[2]), calls=pool.calls, gpu_s=pool.gpu_s, lookup_s=pool.lookup_s,
                 merge_s=pool.merge_s, peak_mask_bytes=pool.peak, evictions=pool.evictions,
                 signature=signature, kick_threshold=kick_threshold(len(objects)) if alg == "ILS" else None)
    assert sum(pool.hits.values()) == pool.rep_nfv_cal
    stats.update(initial_bins=int(result[3]), initial_u_star=float(result[5]),
                 time_limit_s=search_limit_s,
                 complete=ls == budget or (search_limit_s is not None and stats["search_s"] >= search_limit_s))
    return dict(stats=stats, history=history, layout=layout, hits=pool.hits)


def main():
    os.chdir(ROOT)
    OUT.mkdir(parents=True, exist_ok=True)
    jobs = list(plan())
    run(("chess", 1, 13, "fixed_CA", 0), True)
    run(("chess", 1, 13, "fixed_CA", 4), True)
    baseline = {}
    with (OUT / "runs.csv").open("w", newline="") as stream:
        writer = None
        for index, job in enumerate(jobs, 1):
            if job[2:] == (13, "fixed_CA", 2):
                print(time.ctime(), "Validating", job[0], flush=True)
                try:
                    validate_real(job[0])
                except Exception:
                    with (OUT / "errors.log").open("a") as errors:
                        print("Validation failed", job[0], file=errors)
                        traceback.print_exc(file=errors)
                    traceback.print_exc()
            path = OUT / ("_".join(map(str, job)) + ".json")
            if not path.exists():
                gc.collect()
                print(time.ctime(), index, len(jobs), job, flush=True)
                try:
                    record = run(job)
                    tmp = path.with_suffix(".tmp")
                    tmp.write_text(json.dumps(record, default=lambda x: x.item()))
                    tmp.replace(path)
                except Exception:
                    with (OUT / "errors.log").open("a") as errors:
                        print(job, file=errors)
                        traceback.print_exc(file=errors)
                    traceback.print_exc()
                    continue
            row = json.loads(path.read_text())["stats"]
            if row["algorithm"] == "ILS" and row.get("kick_threshold") != kick_threshold(row["n"]):
                raise ValueError(f"Incompatible ILS checkpoint: {path}")
            row.setdefault("kick_threshold", None)
            row["same_layout"] = row["signature"] == baseline.setdefault(job[:-1], row["signature"])
            if writer is None:
                writer = csv.DictWriter(stream, fieldnames=row)
                writer.writeheader()
            writer.writerow(row)
            stream.flush()
            print(row["total_s"], row["ls"], row["same_layout"], flush=True)


if __name__ == "__main__":
    main()
