from pathlib import Path
import os,sys,json,csv,platform,hashlib
root=Path(__file__).resolve().parent
sys.path.insert(0,str(root/'test'))
import run_strip_experiments as ca
import numpy,numba,scipy
from numba import cuda
def digest(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def main():
 index=int(sys.argv[1]);out=Path(sys.argv[2]).resolve()
 assert 0<=index<144
 dataset=list(ca.BASES)[index//6];start=1+5*(index%6)
 smoke='--smoke' in sys.argv
 if smoke:dataset='shapesnew'
 cases=out/'cases';cases.mkdir(parents=True,exist_ok=True)
 manifest=root/'manifest.json'
 for f,h in json.loads(manifest.read_text()).items():
  if digest(root/f)!=h:raise RuntimeError(f'Input changed: {f}')
 gpu=cuda.get_current_device()
 meta=dict(gpu=gpu.name.decode() if isinstance(gpu.name,bytes) else str(gpu.name),node=platform.node(),job=os.getenv('SLURM_JOB_ID','local'),task=index,python=platform.python_version(),numpy=numpy.__version__,scipy=scipy.__version__,numba=numba.__version__,bundle_sha256=digest(manifest))
 print(meta,flush=True)
 warm=out/'warmup'/str(index)
 warm.mkdir(exist_ok=True,parents=True)
 ca.run_case('shapesnew','supplied','random',0,'launcher10',root/'data',warm,False)
 for seed in range(start,start+(1 if smoke else 5)):
  pair=[]
  modes=['fixed','launcher10']
  if seed%2==0:modes.reverse()
  for mode in modes:
   tag=f'{dataset}__supplied__random__{seed}__{mode}'
   path=cases/(tag+'.json');pose=out/'placements'/(tag+'.json')
   if path.exists():
    r=json.loads(path.read_text())
    assert r['bundle_sha256']==meta['bundle_sha256'] and digest(pose)==r['pose_sha256']
   else:
    r=ca.run_case(dataset,'supplied','random',seed,mode,root/'data',out,False)
    assert r['case_id']==tag and r['orientations_tried']==r['expected_pieces']*r['orientation_transforms']
    p=json.loads(pose.read_text())
    assert all(t['orientation']=='x_0' for t in p['placements']) or mode=='launcher10'
    r.update(meta,pose_sha256=digest(pose))
    tmp=path.with_suffix('.tmp');tmp.write_text(json.dumps(r,indent=2));tmp.replace(path)
   pair.append(r)
   print(tag,r['height_voxels'],r['packing_seconds'],flush=True)
  assert pair[0]['sequence_sha256']==pair[1]['sequence_sha256']
if __name__=='__main__':main()
