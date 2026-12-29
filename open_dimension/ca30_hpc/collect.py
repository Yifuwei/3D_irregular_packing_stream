from pathlib import Path
import csv,sys,json,hashlib,statistics as st
root=Path(__file__).resolve().parent
out=Path(sys.argv[1])
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def read(f):return list(csv.DictReader((root/f).open(encoding='utf-8-sig')))
def save(name,rows):
 with (out/name).open('w',newline='') as f:
  if rows:
   w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
spec=read('instances.csv')
ref={r['dataset']:r for r in read('paper_references.csv')}
raw=[];summary=[];pairs=[];missing=set()
signature=sha(root/'manifest.json')
for i,item in enumerate(spec):
 d=item['dataset'];groups=[]
 for mode in ['fixed','launcher10']:
  g={};groups.append(g)
  for seed in range(1,31):
   file=f'{d}__supplied__random__{seed}__{mode}.json'
   case=out/'cases'/file
   if not case.exists():missing.add(i*6+(seed-1)//5);continue
   r=json.loads(case.read_text())
   assert r['bundle_sha256']==signature and r['pose_sha256']==sha(out/'placements'/file)
   assert r['case_id']==case.stem and r['dataset']==d and r['rotation_mode']==mode and r['seed']==seed
   assert r['all_pieces_packed'] and r['no_overlap'] and r['no_truncation'] and not r['accessibility']
   assert [r[k] for k in ['packed_pieces','base_x_voxels','base_y_voxels']]==[int(item[k]) for k in ['pieces','width','depth']]
   g[seed]=r;raw.append(r)
  if not g:continue
  heights=[r['height_voxels'] for r in g.values()]
  times=[r['packing_seconds'] for r in g.values()]
  gpu=sorted({r['gpu'] for r in g.values()})
  best=min(g,key=lambda s:g[s]['height_voxels'])
  factor=1 if int(ref[d]['table'])<=8 else g[best]['header_voxel_size']
  summary.append(dict(**item,orientations=g[best]['orientation_transforms'],n=len(g),status='Complete' if len(g)==30 else 'Partial',mean_voxels=st.mean(heights),min_voxels=min(heights),sd_voxels=st.stdev(heights) if len(g)>1 else None,best_seeds=' '.join(str(s) for s in g if g[s]['height_voxels']==min(heights)),best_layout='placements/'+g[best]['case_id']+'.json',unit='voxels' if factor==1 else 'header units',mean_height=st.mean(heights)*factor,best_height=min(heights)*factor,paper_fixed_best=ref[d]['fixed_reference_best'] if mode=='fixed' else None,scope='Internal only' if mode!='fixed' else 'Check base and scale' if d=='engine' or factor!=1 else 'Voxel reference',gpu=' / '.join(gpu),mean_seconds=st.mean(times) if len(gpu)==1 else None,sd_seconds=st.stdev(times) if len(times)>1 and len(gpu)==1 else None,best_run_seconds=g[best]['packing_seconds']))
 a,b=groups;seeds=sorted(a.keys()&b.keys())
 if seeds:
  assert all(a[s]['sequence_sha256']==b[s]['sequence_sha256'] and a[s]['occupied_voxels']==b[s]['occupied_voxels'] for s in seeds)
  x,y=[[g[s]['height_voxels'] for s in seeds] for g in groups]
  dif=[u-v for u,v in zip(x,y)]
  pairs.append(dict(dataset=d,n=len(seeds),fixed_mean=st.mean(x),ten_mean=st.mean(y),fixed_best=min(x),ten_best=min(y),reduction_pct=100*(1-st.mean(y)/st.mean(x)),ten_lower=sum(t>0 for t in dif),ties=dif.count(0),ten_higher=sum(t<0 for t in dif)))
save('all_runs.csv',raw);save('summary.csv',summary);save('paired.csv',pairs)
(out/'missing_ids.txt').write_text(','.join(map(str,sorted(missing))))
print(len(raw),'verified runs;',len(missing),'array tasks need completion;',sorted(set(r['gpu'] for r in raw)))
if missing and '--partial' not in sys.argv:sys.exit(2)
