"""Aggregate completed trials. Compare only runs matched on all experimental factors."""
import csv
import json
import sys
import statistics
import time
from pathlib import Path

BASE = Path(__file__).resolve().parents[1] / "result"
OUT = BASE / "nfv_summary_B"
SOURCES = {24: BASE / "nfv_study_B", 10: BASE / "nfv_study_B_10"}


def save(name, rows):
    path = OUT / name
    tmp = path.with_suffix(".tmp")
    with tmp.open("w", newline="", encoding="utf-8-sig") as f:
        if rows:
            writer = csv.DictWriter(f, fieldnames=rows[0])
            writer.writeheader()
            writer.writerows(rows)
    tmp.replace(path)


def build():
    OUT.mkdir(exist_ok=True)
    trials = {}
    raw, paired, cross = [], [], []
    for count, folder in SOURCES.items():
        for path in sorted(folder.glob("*.json")):
            row = json.loads(path.read_text())["stats"]
            row.setdefault("kick_threshold", None)
            if row["algorithm"] == "ILS" and row["kick_threshold"] != ((row["n"] + 1) // 2) * 24:
                raise ValueError(f"Unexpected kick threshold in {path}")
            key = tuple(row[k] for k in ("dataset", "scale", "seed", "algorithm", "budget"))
            trials.setdefault(key, {})[count, row["method"]] = row
            raw.append(dict(orientations=count, **row))
    save("trials.csv", raw)
    for key, group in sorted(trials.items()):
        factors = dict(zip(("dataset", "scale", "seed", "algorithm", "budget"), key))
        for (count, method), row in sorted(group.items()):
            if not row["complete"]:
                continue
            metric = "search_s" if row["algorithm"] == "ILS" else "total_s"
            if count == 24 and (10, method) in group and group[10, method]["complete"]:
                other = group[10, method]
                cross.append(dict(**factors, method=method, seconds10=other[metric],
                    seconds24=row[metric], ratio24_to_10=row[metric]/other[metric],
                    bins10=other["bins"], bins24=row["bins"], u10=other["u_star"], u24=row["u_star"]))
            ref = group.get((count, "M0"))
            if method == "M0" or not ref or not ref["complete"]:
                continue
            q = "search" if metric == "search_s" else "ca"
            queries = row[q+"_queries"]
            paired.append(dict(**factors, orientations=count, method=method,
                match=ref["signature"] == row["signature"] and ref["kicks"] == row["kicks"],
                bins=row["bins"], u_star=row["u_star"], kicks=row["kicks"],
                off_s=ref[metric], on_s=row[metric], speedup=ref[metric]/row[metric],
                saving_pct=100*(1-row[metric]/ref[metric]), end_to_end_speedup=ref["total_s"]/row["total_s"],
                queries=queries, misses=row[q+"_misses"],
                hit_pct=100*(1-row[q+"_misses"]/queries) if queries else ""))
    save("paired.csv", paired)
    save("orientation_comparison.csv", cross)
    groups = {}
    for r in paired:
        if r["match"]:
            groups.setdefault((r["orientations"],r["method"],r["algorithm"],r["scale"]), []).append(r)
    lines = ["# NFV 实验汇总", "", time.strftime("%Y-%m-%d %H:%M:%S"),
             "", "已记录 %d 次运行，形成 %d 组 M0 对照。布局或 kick 次数不一致的 %d 组不计入下表。" %
             (len(raw),len(paired),sum(not r["match"] for r in paired)), "",
             "CA 使用总时间。ILS 使用搜索阶段时间，包含 kick，沿用初始构造的缓存。加速比取配对几何平均，大于 1 表示加速。", "",
             "|方向|方法|算法|倍数|配对数|加速组数|加速比|端到端加速比|",
             "|---:|---|---|---:|---:|---:|---:|---:|"]
    for k, rows in sorted(groups.items()):
        lines.append("|%d|%s|%s|%d|%d|%d|%.3f|%.3f|" % (*k,len(rows),sum(r["speedup"]>1 for r in rows),
            statistics.geometric_mean(r["speedup"] for r in rows),
            statistics.geometric_mean(r["end_to_end_speedup"] for r in rows)))
    (OUT / "report.md").write_text("\n".join(lines)+"\n", encoding="utf-8")
    print(len(raw), len(paired), len(cross), flush=True)


def follow(pid):
    import ctypes
    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel.OpenProcess.restype = ctypes.c_void_p
    handle = kernel.OpenProcess(0x100000, False, pid)
    if not handle:
        raise ctypes.WinError(ctypes.get_last_error())
    last = None
    try:
        while True:
            state = tuple((p / "runs.csv").stat().st_size if (p / "runs.csv").exists() else 0
                          for p in SOURCES.values())
            if state != last:
                try:
                    build()
                    last = state
                except PermissionError:
                    pass
            result = kernel.WaitForSingleObject(ctypes.c_void_p(handle), 60000)
            if result == 0:
                break
            if result != 258:
                raise ctypes.WinError(ctypes.get_last_error())
    finally:
        kernel.CloseHandle(ctypes.c_void_p(handle))


if __name__ == "__main__":
    if len(sys.argv) == 2:
        follow(int(sys.argv[1]))
    build()
