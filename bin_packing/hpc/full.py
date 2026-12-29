"""Re-run the original Table 6 design. One task = one independently seeded run."""
import argparse
import ast
from collections import Counter, defaultdict
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import random
import statistics
import sys
import time

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
TABLE = ROOT / "result/Table_6_full_comparison_raw.csv"
ALGS = ("CA", "improved_ILS", "improved_GRASP", "improved_GRASP_ILS")
PROTOCOL = "piece-trials-v2"
UNCHANGED = ("CA", "improved_GRASP")
KEY = ("dataset", "bin_shape", "sequence_seed", "weight_level", "radiation_level")


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


def save(path, obj):
    tmp = path.with_suffix(f".{os.getpid()}.tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, default=lambda x:x.item(), allow_nan=False, indent=2), encoding="utf8")
    tmp.replace(path)


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf8") as stream:
        w = csv.DictWriter(stream, fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)


def instance(r):
    name, shape, seed, weight, radiation = (r[k] for k in KEY)
    if weight == "none":
        return ROOT / "instances" / f"{name}_seq{seed}_{shape}_999999_1.txt"
    tag = "_".join([name.replace("_normal", ""), shape[:2].upper(),
                    "W"+weight[0].upper(), "R"+radiation[0].upper(),
                    "S"+str(("3", "7", "13").index(seed)+1)])
    return ROOT / "novel_instance" / (tag+".txt")


def inputs(r):
    path = instance(r)
    head, *pieces = path.read_text(encoding="utf-8-sig").splitlines()
    shape, dimensions, radio, weight = head.split("\t")
    size = tuple(ast.literal_eval(dimensions))
    require(shape == r["bin_shape"] and len(size) == 3, path)
    parts = [p.split() for p in pieces if p.strip()]
    volume = math.prod(size) * (math.pi/4 if shape == "cylinder" else 1)
    if r["weight_level"] == "none":
        return size, parts, volume, sum(float(p[2]) for p in parts)+1
    return size, parts, float(weight), float(radio)


def prepare(args):
    out = args.out
    raw = list(csv.DictReader(TABLE.open(encoding="utf-8-sig")))
    rows, checked, files = [], set(), set()
    for r in raw:
        key = tuple(r[k] for k in KEY)
        alg = r["algorithm"]
        require(alg in ALGS and r["accessible_check"] == "TRUE", key)
        if key not in checked:
            size, parts, weight, radio = inputs(r)
            require(parts and all(len(p)==4 for p in parts), key)
            for p in parts:
                files.add(p[0].removeprefix("../"))
            if key[3] != "none":
                require(math.isclose(weight, float(r["weight_capacity"]), rel_tol=1e-7)
                        and math.isclose(radio, float(r["radiation_capacity"]), rel_tol=1e-7), key)
            checked.add(key)
        seeds = json.loads(r["internal_seeds"]) if r["internal_seeds"] else dict.fromkeys(
            ("piece","position","kick","global"), int(key[2]))
        row = dict(zip(KEY, key))
        row.update(algorithm=alg, seeds=seeds, pes=r["pes"], selection_range=r["selection_range"],
                   pool=not (args.engine == "off" and key[0] == "engine"))
        rows.append(row)
    require(len(checked)==450 and len(rows)==len({tuple(r[k] for k in KEY)+(r["algorithm"],)
            for r in rows})==1800, "Incomplete or duplicate Table 6 cells")
    paths = {f.relative_to(ROOT/"data").as_posix() for f in (ROOT/"data").rglob("*.binvox")}
    require(files <= paths, sorted(files-paths))
    if args.smoke:
        rows = [r for r in rows if r["dataset"]=="shapesnew" and r["sequence_seed"]=="3"
                and ((r["bin_shape"]=="cube" and r["weight_level"]==r["radiation_level"]=="strong")
                     or (r["bin_shape"]=="cylinder" and r["weight_level"]=="none"))]
    if args.engine == "paired":
        rows.extend([dict(r,pool=False) for r in rows if r["dataset"]=="engine"])
    rows.sort(key=lambda r:(r["dataset"],r["bin_shape"],r["sequence_seed"],r["weight_level"],
                            r["radiation_level"],not r["pool"],ALGS.index(r["algorithm"])))
    config = dict(protocol=PROTOCOL, poses=args.poses, seconds=args.seconds, kick=args.kick, smoke=args.smoke,
                  engine=args.engine, pool_size=args.pool_size, tasks=rows)
    config["id"] = hashlib.sha256(json.dumps(config,sort_keys=True).encode()).hexdigest()
    out.mkdir(parents=True,exist_ok=True)
    for sub in ("logs","results"):
        (out/sub).mkdir(exist_ok=True)
    path=out/"plan.json"
    if path.exists():
        require(json.loads(path.read_text())==config,"Use a separate output directory for this configuration")
    else:
        save(path,config)
    write_csv(out/"tasks.csv",[dict(index=i,**r) for i,r in enumerate(rows)])
    print("Validated",len(checked),"instances,",len(files),"meshes.",len(rows),"tasks",Counter(r["algorithm"] for r in rows))


def validate(result, objects, size, shape, weight, radio, labels):
    import numpy as np
    layout, grids, order = result[6], result[8], result[9]
    require(len(layout)==len(grids)==len(order) and sorted(i for ids in order for i in ids)==list(range(len(objects))),"Piece coverage")
    volumes, placements = [], []
    for b,(group, grid, ids) in enumerate(zip(layout,grids,order)):
        require(len(group)==len(ids) and group,"Bin records")
        occ=np.zeros(size,bool)
        volumes.append(sum(objects[i]["volume"] for i in ids))
        require(volumes[-1]<=weight+1e-8 and sum(objects[i]["radio"] for i in ids)<=radio+1e-8,"Capacity")
        for p,i in zip(group,ids):
            label=p["orientation"]
            require(label in labels,"Unexpected orientation")
            axes,d=label.split("_")
            a=objects[i]["array"]
            for axis in axes:
                a=np.rot90(a,int(d)//90,axes={"x":(1,2),"y":(0,2),"z":(0,1)}[axis])
            v=np.argwhere(a)
            pos=list(map(int,p["translation"]))
            v=v-v.min(axis=0)+pos
            require((v>=0).all() and (v<size).all(),"Out of bounds")
            if shape=="cylinder":
                require((((v[:,:2]-size[0]/2)**2).sum(1)<=(size[0]/2)**2).all(),"Cylinder")
            ix=tuple(v.T)
            require(not occ[ix].any() and p["array"][ix].all() and np.count_nonzero(p["array"])==len(v),"Geometry")
            occ[ix]=True
            placements.append([b,int(i),str(label),pos])
        require(np.array_equal(occ,grid),"Grid")
    volume=math.prod(size)*(math.pi/4 if shape=="cylinder" else 1)
    rates=[v/volume for v in volumes]
    u=statistics.mean(rates)
    us=(sum(rates)-min(rates))/(len(rates)-1) if len(rates)>1 else u
    require(result[0]==len(layout) and abs(result[1]-u)<1e-9 and abs(result[2]-us)<1e-9,"Objective")
    return placements,volume


def solve(plan,r):
    os.chdir(ROOT/"test")
    sys.path[:0]=[str(ROOT/"src"),str(ROOT/"test")]
    import numpy as np
    from numba import cuda
    import code_launcher as loader
    import new_ILS_southampton as alg
    import function_lib as lib
    size,parts,weight,radio=inputs(r)
    shape=r["bin_shape"]
    objects, models=[],{}
    for path,v,rad,t in parts:
        if path not in models:
            model=loader.read_binvox_file("../",path,normalise=True).astype(int)
            require(all(a<=b for a,b in zip(model.shape,size)),path)
            models[path]=(loader.pre_normalised_object(model,size),lib.get_bounding_box(model))
        array,box=models[path]
        objects.append(dict(array=array.copy(),aabb=box,volume=int(v),radio=float(rad),
                            piece_type=int(t),translation=(0,0,0),orientation="x_0",bin_position=None))
    opts,labels=lib.orientation_options()
    if plan["poses"]==10:
        opts=(opts[0],list("xyz"))
        labels=[s for s in labels if len(s.split("_")[0])==1]
    require(len(set(labels))==plan["poses"],"Invalid orientations")
    pool=lib.NFV_POOL(plan["pool_size"])
    seeds=r["seeds"]
    random.seed(seeds["global"])
    np.random.seed(seeds["kick"])
    counts=Counter()
    def observe(kind,state):
        counts[kind]+=1
    constrained=r["weight_level"]!="none"
    algname=r["algorithm"]
    kick=((len(parts)+1)//2)*(24 if plan["kick"]=="scaled" else 1)
    kw=dict(object_info_total=objects,nfv_pool=pool,ifv_pool=lib.IFV_POOL(),
            max_radio=radio,rho=1.,orientations=opts,ils_orientations=opts,orientations_list=labels,
            packing_alg="SCH",selection_type="bounding_box",selection_range=r["selection_range"],
            accessible_check=True,SCH_nesting_strategy=r["pes"],orien_evaluation=r["pes"],
            container_size=size,container_shape=shape,flag_NFV_POOL=r["pool"],
            piece_seed=seeds["piece"],position_seed=seeds["position"],radio_priority=constrained,
            cache_first_fit=True,max_weight=weight,weight_factor=1.,packing_observer=observe,
            time_limit=plan["seconds"])
    if algname=="CA":
        kw.update(ALG="fixed_CA",iteration_limit=0,time_limit=None)
    if algname=="improved_ILS":
        kw.update(ALG="ILS",iteration_limit=None)
    if algname in ("improved_ILS","improved_GRASP_ILS"):
        kw.update(kick_trigger_time=kick,kick_level="large",
                  trial_observer=lambda: counts.update(["piece_trials"]))
    if "GRASP" in algname:
        kw.update(rcl_tolerance=0.10,alpha=1,restart_limit=None)
    if algname=="improved_GRASP_ILS":
        kw.update(kick_seed=seeds["kick"],iter_limit_per_iter=None)
    if algname=="improved_GRASP":
        kw.update(iter_limit_per_iter=1,ls_policy="systematic",ls_evaluation_limit=None)
    cuda.synchronize()
    start=time.perf_counter()
    result=getattr(alg,"improved_ILS" if algname=="CA" else algname)(**kw)
    cuda.synchronize()
    elapsed=time.perf_counter()-start
    placements,volume=validate(result,objects,size,shape,weight,radio,labels)
    require(counts["construction"]>=1,"No construction")
    require(not plan["smoke"] or pool.all_nfv_cal>0,"Pool not exercised")
    return dict(M=int(result[0]),U=float(result[1]),U_star=float(result[2]),
                M_minus_U_star=float(result[0]-result[2]),VACS=float((result[0]-result[2])*volume),
                algorithm_time_s=elapsed,weight_capacity=weight,radiation_capacity=radio,
                piece_trials=counts["piece_trials"] if algname not in UNCHANGED else None,
                construction=counts["construction"],ls=counts["ls"],kicks=counts["kick"],
                kick_threshold=kw.get("kick_trigger_time"),queries=pool.all_nfv_cal,
                hits=pool.rep_nfv_cal,misses=pool.val_nfv_cal,placements=placements,
                gpu=str(cuda.current_context().device.name),validation_ok=True)

def read_result(out,p,i):
    try:
        data=json.loads((out/"results"/f"{i}.json").read_text(encoding="utf8"))
        if data["id"]==p["id"] and data["task"]==p["tasks"][i] and data["result"]["validation_ok"]:
            return data["result"]
    except (FileNotFoundError,ValueError,KeyError):
        pass


def worker(out,p,i):
    require(0<=i<len(p["tasks"]),"Bad index")
    if read_result(out,p,i):
        return
    task=p["tasks"][i]
    result=solve(p,task)
    save(out/"results"/f"{i}.json",dict(id=p["id"],task=task,result=result))
    print(i,task["algorithm"],result["M"],result["queries"],result["algorithm_time_s"],flush=True)


def collect(out,p):
    rows=[]
    missing=[]
    baseline={}
    groups=defaultdict(list)
    for i,r in enumerate(p["tasks"]):
        v=read_result(out,p,i)
        if not v:
            missing.append(i)
            continue
        v.pop("placements")
        row=dict(index=i,**r,**v,source_id=json.loads((out/"results"/f"{i}.json").read_text(encoding="utf8")).get("source_id",p["id"]))
        rows.append(row)
        key=tuple(r[k] for k in KEY)+(r["pool"],)
        if r["algorithm"]=="CA":
            baseline[key]=v["M"]
        group=("bin_shape","weight_level","radiation_level","algorithm")
        groups[tuple(r[k] for k in group)].append((key,row))
    save(out/"missing.json",missing)
    print(len(rows),"complete,",len(missing),"missing")
    if rows:
        write_csv(out/"runs.csv",rows)
    if missing:
        raise SystemExit(1)
    summary=[]
    for g,items in groups.items():
        means={k:statistics.mean(r[k] for _,r in items) for k in
               ("M","U","U_star","M_minus_U_star","VACS","algorithm_time_s","queries","hits")}
        summary.append(dict(zip(group,g),n=len(items),**means,
                            BR=sum(r["M"]<baseline[key] for key,r in items)/len(items)))
    write_csv(out/"summary.csv",summary)
def submit(a,p):
    import subprocess
    import shlex
    out=a.out
    pending=[i for i in range(len(p["tasks"])) if not read_result(out,p,i)]
    if a.ils_only:
        pending=[i for i in pending if p["tasks"][i]["algorithm"] not in UNCHANGED]
    print("Pending",len(pending))
    previous=None
    for start in range(0,len(pending),450):
        ids=pending[start:start+450]
        path=out/("indices-"+hashlib.sha256(str(ids).encode()).hexdigest()[:16]+".json")
        save(path,ids)
        cmd=["sbatch","--parsable","--job-name=T6trial","--partition="+a.partition,
             "--gres=gpu:1","--cpus-per-task=4","--mem=48G","--time=02:00:00",
             "--output="+str(out/"logs/%A_%a.log"),f"--array=0-{len(ids)-1}%{a.parallel}"]
        if previous:
            cmd.append("--dependency=afterany:"+previous)
        cmd.extend(map(str,[HERE/"worker.sh",HERE/"full.py",out,path]))
        if a.dry_run:
            print(shlex.join(cmd))
            previous="PREVIOUS"
        else:
            previous=subprocess.check_output(cmd,text=True).strip().split(";")[0]
            require(previous.isdigit(),previous)
            print("Submitted",previous,flush=True)


def reuse(out, plan, source):
    # Only accept an exact match to the original plan, including task order and seeds.
    old = json.loads((source/"plan.json").read_text(encoding="utf8"))
    expected = {k:v for k,v in plan.items() if k not in ("protocol","id")}
    expected["id"] = hashlib.sha256(json.dumps(expected,sort_keys=True).encode()).hexdigest()
    require(old == expected, "Incompatible source plan")
    imported = 0
    for i,task in enumerate(plan["tasks"]):
        if task["algorithm"] not in UNCHANGED or read_result(out,plan,i):
            continue
        result = read_result(source,old,i)
        if result:
            result["piece_trials"] = None
            save(out/"results"/f"{i}.json",dict(id=plan["id"],task=task,
                 source_id=old["id"],result=result))
            imported += 1
    print("Imported",imported,"validated CA/GRASP results")


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("action",choices=["prepare","submit","worker","collect"])
    parser.add_argument("out",type=Path)
    parser.add_argument("--reuse",type=Path)
    parser.add_argument("--ils-only",action="store_true")
    parser.add_argument("--smoke",action="store_true")
    parser.add_argument("--parallel",type=int,default=6)
    parser.add_argument("--partition",default="gpu")
    parser.add_argument("--dry-run",action="store_true")
    parser.add_argument("--indices",type=Path)
    parser.add_argument("--index",type=int)
    a=parser.parse_args()
    a.out=a.out.resolve()
    if a.action=="prepare":
        a.poses,a.engine,a.kick,a.pool_size=10,"on","original",3000
        a.seconds=9 if a.smoke else 3600
        prepare(a)
        if a.reuse:
            reuse(a.out,json.loads((a.out/"plan.json").read_text()),a.reuse)
        return
    p=json.loads((a.out/"plan.json").read_text(encoding="utf8"))
    require(p.get("protocol")==PROTOCOL,"Legacy plan: prepare a new output directory with --reuse")
    digest=p.pop("id")
    require(hashlib.sha256(json.dumps(p,sort_keys=True).encode()).hexdigest()==digest,"Changed plan")
    p["id"]=digest
    if a.action=="submit":
        require(a.parallel>0,"Invalid parallelism")
        submit(a,p)
    elif a.action=="worker":
        require(a.index is not None and a.index>=0,"Missing index")
        worker(a.out,p,json.loads(a.indices.read_text())[a.index] if a.indices else a.index)
    else:
        collect(a.out,p)


if __name__=="__main__":
    main()
