"""Reproducible constructive strip-packing experiments; no source data mutation."""
import argparse,copy,csv,hashlib,json,math,os,platform,sys,time,traceback
from pathlib import Path
import numpy as np
from scipy.ndimage import binary_fill_holes

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'src'))
import binvox_rw
import function_lib as f
from packing_iter_ls import packing_3D_voxel_lookback
from strip_packing_core import construct,oriented_candidates,packing_height,PackingError

BASES={'chess':(50,50),'engine':(83,83),'liu':(150,150),
 'Merged1_normal':(88,88),'Merged2_normal':(111,111),'Merged3_normal':(127,127),'Merged4_normal':(139,139),'Merged5_normal':(150,150),
 'St_05_Example3_normal':(141,150),'st04_Example2_normal':(150,129),'st04_Example3_normal':(150,129),'st04_Example4_normal':(150,129),'st04_Example5_normal':(150,129),'st05_e2':(150,129),'shapesnew':(20,20)}
BLOB_REFERENCES={'blobs1': 'small_round', 'blobs2': 'small_med', 'blobs3': 'small_peaks', 'blobs4': 'light_round', 'blobs5': 'light_med', 'blobs6': 'light_peaks', 'blobs7': 'med_round', 'blobs8': 'med_med', 'blobs9': 'med_peaks'}
BASES.update({'blobs1': (78, 78), 'blobs2': (78, 78), 'blobs3': (78, 78), 'blobs4': (84, 84), 'blobs5': (84, 84), 'blobs6': (84, 84), 'blobs7': (90, 90), 'blobs8': (90, 90), 'blobs9': (90, 90)})
DEFAULT_PROJECT=HERE.parent

def load_dataset(name,data_dir):
    description=(data_dir/'InstanceDescription'/'blobs'/(BLOB_REFERENCES[name]+'.txt')) if name in BLOB_REFERENCES else data_dir/'InstanceDescription'/(name+'.txt')
    lines=[s.strip() for s in description.read_text().splitlines() if s.strip()]
    original=tuple(map(float,lines[0].split()[1:]));items=[];headers=[];hashes={}
    for kind,line in enumerate(lines[1:],777):
        reference,count=line.rsplit(None,1)
        file=(description.parent/reference).resolve()
        if not file.exists():file=Path(str(file).replace('Stoyan_2004\\normal\\','Stoyan2004\\'))
        hashes[str(file)]=hashlib.sha256(file.read_bytes()).hexdigest()
        with file.open('rb') as source:model=binvox_rw.read_as_3d_array(source)
        xyz=np.nonzero(model.data)
        arr=np.ascontiguousarray(model.data[tuple(slice(int(v.min()),int(v.max())+1) for v in xyz)],dtype=np.uint8)
        resolution=float(model.scale)/int(model.dims[0]);headers.append(resolution)
        filled_volume=int(binary_fill_holes(arr).sum())
        for demand_index in range(int(count)):
            items.append(dict(array=arr,aabb=arr.shape,orientation='x_0',translation=(0,0,0),piece_type=kind,volume=filled_volume,
                raw_voxels=int(arr.sum()),aabb_volume=int(np.prod(arr.shape)),radio=0,
                piece_id=f'{kind}_{demand_index}',source_file=str(file)))
    sizes=set(headers);r=next(iter(sizes)) if len(sizes)==1 else None
    return items,original,r,hashes

def independently_validate(layout,scene,originals,cap):
    counts=np.zeros(scene.shape,dtype=np.uint16);expected={p['piece_id']:p for p in originals};seen=set();placed=0
    for item in layout:
        identity=item['piece_id']
        if identity in seen:raise AssertionError('Duplicate packed piece')
        seen.add(identity);arr=item['array'];pos=tuple(map(int,item['translation']))
        assert min(pos)>=0 and all(pos[k]+arr.shape[k]<=cap[k] for k in range(3))
        assert int(np.count_nonzero(arr))==expected[identity]['raw_voxels']
        region=tuple(slice(pos[k],pos[k]+arr.shape[k]) for k in range(3));counts[region]+=(arr!=0)
        placed+=int(np.count_nonzero(arr))
    assert seen==set(expected) and int(counts.max())<=1
    assert int(np.count_nonzero(counts))==placed
    np.testing.assert_array_equal(scene,counts)
    return int(np.flatnonzero(np.any(counts,axis=(0,1)))[-1])+1,placed

def run_case(dataset,profile,order,seed,rotations,data_dir,out,accessibility=False):
    started=time.perf_counter();items,original,r,hashes=load_dataset(dataset,data_dir)
    if profile=='header' and dataset in ('engine','shapesnew'):
        raise ValueError('Header-equivalent configuration is unresolved for Engine/Shapes')
    base=BASES[dataset] if profile=='supplied' else tuple(math.floor(v/r+1e-12) for v in original[:2])
    orientations=([0],['x']) if rotations=='fixed' else ([0,90,180,270],['x','y','z'])
    if order=='aabb_volume':items.sort(key=lambda i:(-i['aabb_volume'],i['piece_id']))
    elif order=='volume':items.sort(key=lambda i:(-i['volume'],i['piece_id']))
    elif order=='random':np.random.default_rng(seed).shuffle(items)
    else:raise ValueError(order)
    # A feasible vertical stack supplies an upper bound, so this is an open-height
    # test rather than an arbitrarily height-constrained bin.
    upper=0;maximum_piece_height=0
    for item in items:
        heights=[trial['array'].shape[2] for trial,_,_ in oriented_candidates(item,orientations) if trial['array'].shape[0]<=base[0] and trial['array'].shape[1]<=base[1]]
        if not heights:raise PackingError(f'Piece type {item["piece_type"]} has no orientation fitting base {base}')
        upper+=min(heights)
        maximum_piece_height=max(maximum_piece_height,max(heights))
    stack_upper_bound=upper
    if accessibility:upper+=maximum_piece_height
    dimensions=(*base,upper)
    sequence_hash=hashlib.sha256('|'.join(i['piece_id'] for i in items).encode()).hexdigest()
    load_seconds=time.perf_counter()-started
    np.random.seed(seed)
    f.get_feasible_boundary.empty_nfv_fallbacks=0
    from numba import cuda
    cuda.synchronize()
    start=time.perf_counter()
    layout,scene,_=packing_3D_voxel_lookback(copy.deepcopy(items),f.NFV_POOL(),f.IFV_POOL(),orientations,dimensions,'cube','SCH','height_only','height_only',5,'z','bounding_box',bool(accessibility),True,'bottom_top',False,None,False,False)
    cuda.synchronize()
    elapsed=time.perf_counter()-start
    check_start=time.perf_counter();height,occupied=independently_validate(layout,scene,items,dimensions)
    witnesses=[]
    if accessibility:
        from accessibility_witness import validate_sequential_accessibility
        witnesses=validate_sequential_accessibility(layout,base,height)
    validation=time.perf_counter()-check_start
    identifier=f'{dataset}__{profile}__{order}__{seed}__{rotations}'+('__accessible' if accessibility else '')
    placements=[dict(piece_id=p['piece_id'],piece_type=p['piece_type'],source_file=p['source_file'],orientation=p['orientation'],translation=list(map(int,p['translation'])),extent=list(p['array'].shape),occupied_voxels=p['raw_voxels']) for p in layout]
    (out/'placements').mkdir(parents=True,exist_ok=True)
    (out/'placements'/(identifier+'.json')).write_text(json.dumps(dict(case=identifier,base=base,height_voxels=height,height_cap=upper,sequence_hash=sequence_hash,source_hashes=hashes,placements=placements,accessibility=bool(accessibility),insertion_witnesses=witnesses),indent=2),encoding='utf8')
    diag=construct.last_diagnostics
    return dict(case_id=identifier,dataset=dataset,profile=profile,algorithm='CSH_constructive',position_criterion='height_only',orientation_criterion='height_only',candidate_selection='bottom_top',accessibility=bool(accessibility),sequence_order=order,seed=seed,rotation_mode=rotations,orientation_transforms=1 if rotations=='fixed' else 10,
        base_x_voxels=base[0],base_y_voxels=base[1],height_cap_voxels=upper,height_voxels=height,header_voxel_size=r,
        base_x_header_units=base[0]*r if r else None,base_y_header_units=base[1]*r if r else None,height_header_units=height*r if r else None,
        expected_pieces=len(items),packed_pieces=len(layout),occupied_voxels=occupied,utilisation=occupied/(base[0]*base[1]*height),
        packing_seconds=elapsed,loading_seconds=load_seconds,validation_seconds=validation,all_pieces_packed=True,no_overlap=True,no_truncation=True,
        stack_upper_bound_voxels=stack_upper_bound,accessibility_verified=True if accessibility else None,vertical_insertion_paths=sum(w['path_type']=='vertical' for w in witnesses) if accessibility else None,lateral_insertion_paths=sum(w['path_type']=='lateral_translation' for w in witnesses) if accessibility else None,
        orientations_tried=diag['orientations_tried'],orientations_skipped_bounds=diag['orientations_skipped_bounds'],orientations_without_position=diag['orientations_without_position'],empty_nfv_fallbacks=f.get_feasible_boundary.empty_nfv_fallbacks,
        sequence_sha256=sequence_hash,status='completed',error='',paper_comparability='Fixed orientation; geometry and bin policy must match' if rotations=='fixed' else 'Rotations allowed; not directly comparable with fixed-orientation paper')

