"""Paired NFV study. Stop at the first LS count or search time limit."""
import csv
import gc
import json
import os
from pathlib import Path
from statistics import geometric_mean
import time
import traceback
import nfv_study as study

OUT = study.ROOT.parent / "result" / "nfv_hybrid"
LIMIT = 1000
SEED = 13


def jobs(phase):
    methods = (0, 4) if phase == 1 else (2, 3)
    cases = [(name, 1) for name in study.DATA]
    if phase == 1:
        cases += [("chess", i) for i in range(2, 11)] + [("shapesnew", 20)]
    for name, scale in cases:
        for count in (24, 10):
            for m in methods:
                yield count, name, scale, SEED, m


def save_csv(path, rows):
    if not rows:
        return
    tmp = path.with_suffix(".tmp")
    with tmp.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(path)


def ratio(a, b):
    return a/b if b else None


def stop_reason(r):
    if r["ls"] >= r["budget"] and r["search_s"] <= LIMIT:
        return "count"
    return "time"


def comparison(a, b):
    if a["stop"] == b["stop"] == "count":
        return "seconds", ratio(a["search_s"], b["search_s"])
    if a["stop"] == b["stop"] == "time":
        return "iterations", ratio(b["ls"], a["ls"])
    return "throughput", ratio(b["ls_per_s"], a["ls_per_s"])


def reuse(job):
    count, name, scale, seed, m = job
    folder = "nfv_study_B" if count == 24 else "nfv_study_B_10"
    old = OUT.parent / folder / f"{name}_{scale}_{seed}_ILS_{m}.json"
    if not old.exists():
        return None
    record = json.loads(old.read_text())
    r = record["stats"]
    if not (r["complete"] and r["ls"] == r["budget"] == (1000 if scale == 20 else 100)
            and r["search_s"] <= LIMIT and r["kick_threshold"] == study.kick_threshold(r["n"])):
        return None
    ca = record["history"][0]
    r.update(initial_bins=ca["bins"], initial_u_star=ca["bins"]-ca["best_objective"],
             time_limit_s=LIMIT)
    record["source"] = f"{folder}/{old.name}"
    return record


def manifest(current=None):
    rows = []
    for phase in (1, 2):
        for job in jobs(phase):
            count, name, scale, seed, m = job
            instance = study.ROOT.parent / "instances" / f"{name}_seq{seed}_cube_999999_1.txt"
            parts = instance.read_text().splitlines()[1:]
            n = len(parts) * scale
            checkpoint = OUT / "checkpoints" / ("_".join(map(str,job)) + ".json")
            done = checkpoint.exists()
            old = reuse(job)
            rows.append(dict(phase=phase, dataset=name, scale=scale, seed=seed,
                orientations=count, method=f"M{m}", n=n, types=len({p.split()[-1] for p in parts}),
                ls_limit=1000 if scale==20 else 100, seconds=LIMIT, kick_threshold=study.kick_threshold(n),
                status="saved" if done else "running" if job==current else "pending",
                source=old["source"] if old else "new", checkpoint=checkpoint.name))
    try:
        save_csv(OUT / "plan.csv", rows)
    except PermissionError:
        print("plan.csv locked; retrying at next checkpoint", flush=True)


def report(data, phase):
    folder = OUT / ("M0_M4" if phase == 1 else "combined")
    folder.mkdir(exist_ok=True)
    paired, cross = [], []
    for (count, name, scale, seed, m), r in data.items():
        for prev, now in ((0, 4), (0, 2), (0, 3), (2, 3), (3, 4)):
            a = data.get((count, name, scale, seed, prev))
            if m != now or a is None:
                continue
            metric, value = comparison(a, r)
            paired.append(dict(dataset=name, scale=scale, seed=seed, orientations=count,
                metric=metric, primary_ratio=value, search_before_s=a["search_s"], search_after_s=r["search_s"],
                ca_before_s=a["construction_s"], ca_after_s=r["construction_s"],
                comparison=f"M{prev}_to_M{now}", ca_speedup=ratio(a["construction_s"], r["construction_s"]),
                ls_rate_ratio=ratio(r["ls_per_s"], a["ls_per_s"]), ls_before=a["ls"], ls_after=r["ls"],
                bins_before=a["bins"], bins_after=r["bins"], u_before=a["u_star"], u_after=r["u_star"],
                objective_improvement=a["bins"]-a["u_star"]-r["bins"]+r["u_star"],
                initial_quality_match=a["initial_bins"]==r["initial_bins"] and abs(a["initial_u_star"]-r["initial_u_star"])<1e-9))
        b = data.get((10, name, scale, seed, m))
        if count == 24 and b:
            cross.append(dict(dataset=name,scale=scale,seed=seed,method=r["method"],
                ca_s10=b["construction_s"],ca_s24=r["construction_s"],ls10=b["ls"],ls24=r["ls"],
                rate10=b["ls_per_s"],rate24=r["ls_per_s"],bins10=b["bins"],bins24=r["bins"],
                u10=b["u_star"],u24=r["u_star"]))
    save_csv(folder / "runs.csv", list(data.values()))
    save_csv(folder / "paired.csv", paired)
    save_csv(folder / "orientations.csv", cross)
    total = sum(1 for p in range(1, phase+1) for _ in jobs(p))
    lines = [f"# NFV 混合停止条件实验 · Seed {SEED}", "", f"已完成 {len(data)} / {total} 次。",
             "初始构造单独计时。100 次 LS（Shapes ×20 为 1000 次）或 1000 秒先到即停。计时包含 kick，允许当前评价完成。",
             "两组达到次数上限时比较时间，两组达到时间上限时比较完成次数，混合情况比较吞吐量。下表统一按实际 LS/s 汇总。",
             "比值为配对几何平均，大于 1 表示后一方法更快。目标函数为箱数减 U*，越小越好。", "",
             "|方向|倍数|对比|配对数|CA 加速比|LS 吞吐量比|目标改善组数|",
             "|---:|---:|---|---:|---:|---:|---:|"]
    groups = {}
    for row in paired:
        if row["ls_rate_ratio"]:
            groups.setdefault((row["orientations"],row["scale"],row["comparison"]), []).append(row)
    for k, rows in sorted(groups.items()):
        lines.append("|%d|%d|%s|%d|%.3f|%.3f|%d|" % (*k,len(rows),
            geometric_mean(x["ca_speedup"] for x in rows),
            geometric_mean(x["ls_rate_ratio"] for x in rows),
            sum(x["objective_improvement"] > 1e-9 for x in rows)))
    (folder / "report.md").write_text("\n".join(lines)+"\n",encoding="utf-8")


def main():
    os.chdir(study.ROOT)
    checkpoints = OUT / "checkpoints"
    checkpoints.mkdir(parents=True, exist_ok=True)
    # Old standalone CA measurements remain separate from timings inside ILS.
    prior = []
    for f in sorted((OUT.parent/"nfv_study_B").glob(f"*_{SEED}_fixed_CA_*.json")):
        row = json.loads(f.read_text())["stats"]
        prior.append(dict(orientations=24, **row))
    save_csv(OUT / "prior_CA.csv", prior)
    for m in (0, 4):
        study.run(("chess", 1, SEED, "fixed_CA", m), warm=True)
    data = {}
    for phase in (1, 2):
        for job in jobs(phase):
            count, name, scale, seed, m = job
            study.POSE_COUNT = count
            path = checkpoints / ("_".join(map(str,job)) + ".json")
            fresh = not path.exists()
            record = reuse(job) if fresh else None
            if fresh and record is None:
                manifest(job)
                print(time.ctime(),len(data)+1,job,flush=True)
                gc.collect()
                try:
                    record = study.run((name, scale, seed, "ILS", m), search_limit_s=LIMIT, hybrid=True)
                except Exception:
                    traceback.print_exc()
                    continue
            if fresh:
                tmp = path.with_suffix(".tmp")
                tmp.write_text(json.dumps(record, default=lambda x:x.item()))
                tmp.replace(path)
            record = json.loads(path.read_text())
            r = record["stats"]
            assert r["complete"] and r["budget"] == (1000 if scale == 20 else 100)
            assert r["time_limit_s"] == LIMIT and (r["ls"] == r["budget"] or r["search_s"] >= LIMIT)
            data[job] = dict(orientations=count, source=record.get("source","new"), stop=stop_reason(r),
                             ls_per_s=r["ls"]/r["search_s"], **r)
            print("Finished" if fresh else "Reused",r["construction_s"],r["search_s"],r["ls"],flush=True)
            try:
                report(data,phase)
            except PermissionError:
                traceback.print_exc()
        manifest()
        report(data,phase)
        print("Phase",phase,"saved",len(data),flush=True)


if __name__ == "__main__":
    main()
