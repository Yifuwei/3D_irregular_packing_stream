"""Independent, collision-checked top-entry witnesses for sequential insertion."""
import numpy as np
from numba import njit
import function_lib

@njit
def vertical_clear(fixed,points,x,y,z,entry):
    for height in range(z,min(entry,fixed.shape[2]-1)+1):
        for i in range(points.shape[0]):
            px=x+points[i,0];py=y+points[i,1];pz=height+points[i,2]
            if pz<fixed.shape[2] and fixed[px,py,pz]!=0:return False
    return True

@njit
def reverse_bfs_path(free,start,entry):
    nx,ny,nz=free.shape
    parent=np.full(free.shape,-1,dtype=np.int8)
    queue=np.empty(nx*ny*nz,dtype=np.int32)
    sx,sy,sz=start
    if not free[sx,sy,sz]:return np.empty((0,3),dtype=np.int32)
    parent[sx,sy,sz]=6;queue[0]=(sx*ny+sy)*nz+sz
    head=0;tail=1;found=-1
    dx=np.array([0,-1,1,0,0,0]);dy=np.array([0,0,0,-1,1,0]);dz=np.array([1,0,0,0,0,-1])
    while head<tail:
        encoded=queue[head];head+=1
        z=encoded%nz;t=encoded//nz;y=t%ny;x=t//ny
        if z==entry:found=encoded;break
        for direction in range(6):
            a=x+dx[direction];b=y+dy[direction];c=z+dz[direction]
            if a<0 or a>=nx or b<0 or b>=ny or c<0 or c>=nz:continue
            if free[a,b,c] and parent[a,b,c]==-1:
                parent[a,b,c]=direction
                queue[tail]=(a*ny+b)*nz+c;tail+=1
    if found<0:return np.empty((0,3),dtype=np.int32)
    encoded=found;length=1
    while True:
        z=encoded%nz;t=encoded//nz;y=t%ny;x=t//ny
        direction=parent[x,y,z]
        if direction==6:break
        x-=dx[direction];y-=dy[direction];z-=dz[direction]
        encoded=(x*ny+y)*nz+z;length+=1
    path=np.empty((length,3),dtype=np.int32);encoded=found
    for i in range(length):
        z=encoded%nz;t=encoded//nz;y=t%ny;x=t//ny;path[i,0]=x;path[i,1]=y;path[i,2]=z
        direction=parent[x,y,z]
        if direction==6:break
        x-=dx[direction];y-=dy[direction];z-=dz[direction]
        encoded=(x*ny+y)*nz+z
    return path

@njit
def path_is_collision_free(fixed,points,path,base_x,base_y,extent):
    for i in range(path.shape[0]):
        x,y,z=path[i]
        if min(x,y,z)<0 or x+extent[0]>base_x or y+extent[1]>base_y:return False
        if i>0 and np.abs(path[i]-path[i-1]).sum()!=1:return False
        for j in range(points.shape[0]):
            px=x+points[j,0];py=y+points[j,1];pz=z+points[j,2]
            if pz<fixed.shape[2] and fixed[px,py,pz]!=0:return False
    return True

def insertion_witness(fixed,array,position,base):
    """Find a path, then check every state directly against occupied cells.

    BFS uses a recomputed collision mask only when straight vertical motion is
    blocked. The final path check does not rely on that mask or flood propagation.
    """
    entry=fixed.shape[2];points=np.ascontiguousarray(np.argwhere(array!=0),dtype=np.int32)
    position=tuple(int(v) for v in position);extent=tuple(int(v) for v in array.shape)
    if position[2]>entry:raise AssertionError('Unexpected placement above the current layout')
    straight=vertical_clear(fixed,points,*position,entry)
    if straight:
        path=np.array([(position[0],position[1],z) for z in range(entry,position[2]-1,-1)],dtype=np.int32)
    else:
        search_shape=(int(base[0]),int(base[1]),entry+extent[2])
        padded=np.zeros(search_shape,dtype=np.uint8)
        padded[:,:,:entry]=fixed
        legal=(base[0]-extent[0]+1,base[1]-extent[1]+1,entry+1)
        mask=function_lib.get_nfv_gpu(padded,array,search_shape,legal)
        free=np.ascontiguousarray(mask[:legal[0],:legal[1],:legal[2]]==0)
        path=reverse_bfs_path(free,np.array(position,dtype=np.int32),entry)
    if not len(path):raise AssertionError('No fixed-orientation path from above the existing layout')
    assert int(path[0,2])==entry and tuple(path[-1])==position
    if not path_is_collision_free(fixed,points,path,int(base[0]),int(base[1]),np.array(extent,dtype=np.int32)):
        raise AssertionError('Insertion witness intersects the previous geometry or leaves the base')
    return path,'vertical' if straight else 'lateral_translation'

def validate_sequential_accessibility(layout,base,final_height):
    prefix=np.zeros((int(base[0]),int(base[1]),int(final_height)),dtype=np.uint8)
    current_height=0;witnesses=[]
    for item in layout:
        old=prefix[:,:,:current_height]
        path,kind=insertion_witness(old,item['array'],item['translation'],base)
        witnesses.append(dict(piece_id=item['piece_id'],orientation=item['orientation'],path_type=kind,path=path.tolist()))
        position=tuple(int(v) for v in item['translation']);array=item['array']
        region=tuple(slice(position[k],position[k]+array.shape[k]) for k in range(3))
        prefix[region]|=(array!=0)
        current_height=max(current_height,position[2]+array.shape[2])
    assert current_height==final_height
    return witnesses
