# /*
#  * @Author: Yifu Wei 
#  * @Date: 2025-05-27 13:40:23 
#  * @Last Modified by:   Yifu Wei 
#  * @Last Modified time: 2025-05-27 13:40:23 
#  */


from functools import lru_cache

import numpy as np
import math
import binvox_rw
import plotly.graph_objects as go
import plotly.express as px
import kaleido # for saving image cannot delete
import line_profiler
import time 

from plotly.colors import sample_colorscale
from plotly.subplots import make_subplots

from numba import njit, cuda # for GPU acceleration

from skimage.morphology import ball
from scipy.ndimage import binary_fill_holes, binary_dilation, label, binary_propagation

# from threeD_PACKING_VOXEL import get_nfv, visualize_voxel_model, visualize_single_object, get_feasible_boundary

class NFV_POOL:
    """Cache compact collision masks for one set of piece types."""

    planes = {"x": (1, 2), "y": (0, 2), "z": (0, 1)}

    def __init__(self, max_size=3000):
        self.nfv_pool = {}
        self.max_size = max_size
        self.all_nfv_cal = self.val_nfv_cal = self.rep_nfv_cal = 0

    def pre_get_nfv_gpu(self, fix_info, ongoing_info):
        # Index a - b + (extent_B - 1) represents a collision of voxels a, b.
        # Trim translated and container-padded arrays before transferring to CUDA.
        def tight(array):
            bounds = tuple(slice(v.min(), v.max() + 1) for v in np.nonzero(array))
            return array[bounds]

        fixed = tight(fix_info["array"])
        moving = tight(ongoing_info["array"])
        shifted = np.pad(fixed, [(n - 1, 0) for n in moving.shape])
        return get_nfv_gpu(shifted, moving, shifted.shape, shifted.shape).astype(bool, copy=False)

    def get_nfv_key(self, a, b):
        def orientation(item):
            value = item["orientation"]
            return "x_0" if value.endswith("_0") else value

        return (a["piece_type"], orientation(a), b["piece_type"], orientation(b))

    @staticmethod
    @lru_cache(maxsize=32)
    def _rotation(orientation):
        axis, angle = orientation.split("_")
        turns, remainder = divmod(int(angle), 90)
        if remainder:
            raise ValueError("NFV rotations must be multiples of 90 degrees")
        # Match rotate_voxel's np.rot90 convention, including the (x,z) plane.
        matrix = np.eye(3, dtype=np.int8)
        for letter in axis:
            i, j = NFV_POOL.planes[letter]
            for _ in range(turns % 4):
                matrix[i], matrix[j] = -matrix[j], matrix[i].copy()
        matrix.flags.writeable = False
        return matrix

    @staticmethod
    @lru_cache(maxsize=676)
    def _frames(first, second):
        a = NFV_POOL._rotation(first)
        b = NFV_POOL._rotation(second)
        relative = a.T @ b

        def transform(matrix):
            # A signed permutation maps tight boxes by transpose and reversal.
            axes = tuple(np.abs(matrix).argmax(axis=1))
            slices = tuple(slice(None, None, int(sign)) for sign in matrix.sum(axis=1))
            return axes, slices

        return (relative.tobytes(), relative.T.tobytes(),
                transform(a.T), transform(a), transform(-b))

    def key_check(self, key):
        a, first, b, second = key
        relative, inverse, _, forward, reverse = self._frames(first, second)
        mask = self.nfv_pool.get((a, b, relative))
        if mask is None:
            # Swapping pieces negates the difference and changes the base frame.
            mask = self.nfv_pool.get((b, a, inverse))
            if mask is None:
                return {"nfv_type": "no_nfv"}
            forward = reverse
        axes, slices = forward
        return {"nfv_type": "have_nfv", "nfv_array": mask.transpose(axes)[slices]}

    def retrieve_nfv(self, fixed_info, ongoing_info):
        key = self.get_nfv_key(fixed_info, ongoing_info)
        result = self.key_check(key)
        self.all_nfv_cal += 1
        if result["nfv_type"] == "have_nfv":
            self.rep_nfv_cal += 1
            return result["nfv_array"]
        mask = self.pre_get_nfv_gpu(fixed_info, ongoing_info)
        self.store_nfv(key, mask)
        self.val_nfv_cal += 1
        return mask

    def store_nfv(self, key, mask):
        if self.max_size <= 0:
            return
        a, first, b, second = key
        relative, _, (axes, slices), _, _ = self._frames(first, second)
        # Store in the fixed piece's local frame, independent of absolute pose.
        key = (a, b, relative)
        mask = mask.transpose(axes)[slices]
        if key not in self.nfv_pool and len(self.nfv_pool) >= self.max_size:
            self.nfv_pool.pop(next(iter(self.nfv_pool)))
        self.nfv_pool[key] = mask

    def layout_nfv(self, layout, moving, shape):
        result = np.zeros(shape, dtype=bool)
        extent = aabb_rotate(moving["aabb"], moving["orientation"])
        for fixed in layout:
            mask = self.retrieve_nfv(fixed, moving)
            offset = tuple(int(p) - int(n) + 1 for p, n in zip(fixed["translation"], extent))
            insert_add(result, mask, offset)
        return result

    def __str__(self):
        return f"NFV_pool has {len(self.nfv_pool)} pairs of NFV"


class IFV_POOL():

    def __init__(self, max_size=1000):
        self.ifv_pool = {}
        self.max_size = max_size
        self.all_ifv_cal = 0
        self.val_ifv_cal = 0
        self.rep_ifv_cal = 0
        # Same immutable piece-type/orientation identity as the full IFV cache.
        # Side-wall feasibility depends on the cross section, not bin height.
        self.cylinder_xy_pool = {}
    
    def get_key(self,ongoing_info):
        
        return (ongoing_info["piece_type"], ongoing_info["orientation"])
    
    def check_key(self, key, ongoing_info, container_size, container_type):
        # this reads the existing ifv
        # and also store the new ifv 

        if self.ifv_pool is None:
            self.ifv_pool = {}

        trial1 = self.ifv_pool.get(key, False)

        if isinstance(trial1,bool):
            # no ifv in the pool, get the new one
            # print("check key:", container_size)

            ifv = self.get_ifv(ongoing_info, container_size, container_type)
            self.val_ifv_cal += 1
            self.store_ifv(key,ifv)
            return ifv
        
        else:
            self.rep_ifv_cal += 1
            # size_tem = np.shape(trial1)

            # if size_tem[2] < container_size[2]:
            #     pad_width = (
            #                 (0, 0),  
            #                 (0, 0),  
            #                 (0, container_size[2] - trial1.shape[2])  # change Z only
            #             )
            #     trial_modified = np.pad(trial1, pad_width)

            # elif size_tem[2] > container_size[2]:
            #     trial_modified = trial1[:,:,:container_size[2]]

            # else:
            #     return trial1

            return trial1
        
    def store_ifv(self, key, ifv):
        if len(self.ifv_pool) >= self.max_size:
            self.ifv_pool.pop(next(iter(self.ifv_pool)))
        self.ifv_pool[key] = ifv
        

    def retrieve_ifv(self, ongoing_info, container_size, container_type):
        # print("retrieve_ifv:", container_size)
        self.all_ifv_cal += 1
        key = (self.get_key(ongoing_info), tuple(container_size), container_type)
        tem = self.check_key(key, ongoing_info, container_size, container_type)

        return tem
    

    def get_ifv(self, ongoing_info, container_size, container_type):
        
        if container_type == "cube":

            return self.get_ifv_cube(ongoing_info, container_size)

        elif container_type == "cylinder":
            obj_length, obj_width, obj_height = aabb_rotate(ongoing_info["aabb"], ongoing_info["orientation"])  
            # print("get_ifv", container_size)
            # exit(-1)
            xy_key = (self.get_key(ongoing_info), tuple(container_size[:2]))
            xy = self.cylinder_xy_pool.get(xy_key)
            if xy is None:
                xy = njit_cylinder_xy(ongoing_info["array"], obj_length, obj_width,
                                      container_size[0], container_size[1])
                if len(self.cylinder_xy_pool) >= self.max_size:
                    self.cylinder_xy_pool.pop(next(iter(self.cylinder_xy_pool)))
                self.cylinder_xy_pool[xy_key] = xy
            return njit_expand_cylinder_xy(xy, obj_height, container_size[2])

    def get_ifv_cube(self, ongoing_info, container_size): 
            
        h = container_size[0]
        w = container_size[1]
        d = container_size[2]

        ifv = np.zeros((h,w,d), dtype=int)      
        # print("DEBUG: ifv.shape:", ifv.shape, "container_size:", container_size)

        # obj_length, obj_width, obj_height = get_bounding_box(ongoing_info["array"])
        obj_length, obj_width, obj_height = aabb_rotate(ongoing_info["aabb"], ongoing_info["orientation"])      

        available_x = max(0, h - obj_length + 1)
        available_y = max(0, w - obj_width + 1)
        available_z = max(0, d - obj_height + 1)

        ifv[:available_x, :available_y, :available_z] += 1

        return ifv  
    
  
# @njit 
# @profile
def insert_add(big, small, offset):
    """
    Insert `small` into `big` at `offset` by elementwise addition.
    Overlapping region is added; out-of-bound parts are ignored.
    """
    ox, oy, oz = offset
    Bx, By, Bz = big.shape
    sx, sy, sz = small.shape

    # valid overlapping range in big
    b0x, b0y, b0z = max(0, ox), max(0, oy), max(0, oz)
    b1x, b1y, b1z = min(Bx, ox + sx), min(By, oy + sy), min(Bz, oz + sz)

    if b0x >= b1x or b0y >= b1y or b0z >= b1z:
        return big  # no overlap

    # corresponding range in small
    s0x, s0y, s0z = b0x - ox, b0y - oy, b0z - oz
    s1x, s1y, s1z = s0x + (b1x - b0x), s0y + (b1y - b0y), s0z + (b1z - b0z)

    # add into big # just cover instead of sum 
    np.logical_or(big[b0x:b1x, b0y:b1y, b0z:b1z], small[s0x:s1x, s0y:s1y, s0z:s1z],out=big[b0x:b1x, b0y:b1y, b0z:b1z])

    return big

@njit
def njit_get_ifv_cylinder(ongoing_array, obj_length, obj_width, obj_height, container_size): 
    """Standalone IFV calculation; pooled callers also reuse the XY mask."""
    xy = njit_cylinder_xy(ongoing_array, obj_length, obj_width,
                          container_size[0], container_size[1])
    return njit_expand_cylinder_xy(xy, obj_height, container_size[2])


@njit
def njit_expand_cylinder_xy(xy, obj_height, height):
    """Materialize binary IFV with one byte per voxel (formerly int32)."""
    height = int(height)
    ifv = np.zeros((xy.shape[0], xy.shape[1], height), dtype=np.uint8)
    available_z = max(0, height - obj_height + 1)
    for i in range(xy.shape[0]):
        for j in range(xy.shape[1]):
            if xy[i, j]:
                ifv[i, j, :available_z] = 1
    return ifv


@njit
def njit_cylinder_xy(ongoing_array, obj_length, obj_width, length, width):
    """Exact legacy point-containment test using a monotone-chain convex hull.

    Points are collected in lexicographic order, so no sorting or Qhull is
    needed. Empty, singleton and collinear projections are supported.
    """
    h, w = int(length), int(width)
    xy = np.zeros((h, w), dtype=np.uint8)
    available_x = max(0, h - obj_length + 1)
    available_y = max(0, w - obj_width + 1)
    if available_x == 0 or available_y == 0:
        return xy
    projection = max_along_axis_2(ongoing_array)
    points = np.empty((projection.size, 2), dtype=np.int64)
    n = 0
    for x in range(projection.shape[0]):
        for y in range(projection.shape[1]):
            if projection[x, y] == 1:
                points[n, 0], points[n, 1] = x, y
                n += 1
    hull = np.empty((2 * n + 1, 2), dtype=np.int64)
    k = 0
    for p in range(n):
        while k >= 2:
            cross = ((hull[k-1, 0] - hull[k-2, 0]) * (points[p, 1] - hull[k-2, 1])
                     - (hull[k-1, 1] - hull[k-2, 1]) * (points[p, 0] - hull[k-2, 0]))
            if cross > 0:
                break
            k -= 1
        hull[k] = points[p]
        k += 1
    upper_start = k + 1
    for p in range(n - 2, -1, -1):
        while k >= upper_start:
            cross = ((hull[k-1, 0] - hull[k-2, 0]) * (points[p, 1] - hull[k-2, 1])
                     - (hull[k-1, 1] - hull[k-2, 1]) * (points[p, 0] - hull[k-2, 0]))
            if cross > 0:
                break
            k -= 1
        hull[k] = points[p]
        k += 1
    if n > 1:
        k -= 1  # closing point repeats the first vertex
    radius_squared = (h / 2.0) ** 2
    for i in range(available_x):
        for j in range(available_y):
            fits = True
            for p in range(k):
                # Preserve the original np.indices coordinate order, including
                # its swapped centres for non-square cross sections.
                dx = hull[p, 0] + i - w / 2.0
                dy = hull[p, 1] + j - h / 2.0
                if dx * dx + dy * dy > radius_squared:
                    fits = False
                    break
            if fits:
                xy[i, j] = 1
    return xy


@njit
def max_along_axis_2(arr):

    shape_x, shape_y, shape_z = arr.shape
    result = np.zeros((shape_x, shape_y), dtype=arr.dtype)

    for i in range(shape_x):
        for j in range(shape_y):
            for k in range(shape_z):
                
                if arr[i, j, k] == 1:
                    result[i, j] = 1
                    break
    
    return result

def accessibility_check(ongoing_info, nfv, ifv, container_size):
    """_summary_
    This is for checking if there is feasible route to get to the packing position
    NOT necessarily vertical or straight line
    -------------------
    Args:
        ongoing_info (np.array)
        nfv (np.array) no-fit voxel 
        ifv (np.array) inner-fit voxel
        container_size (tuple)
    ---------------------
    return:
        accessible_block - 3D binary np.array
        the small component that allows a accessible route from the top of the container

    """

    nfv_star = 1 - nfv # Get complement of nfv
    # print(type(nfv_star), type(ifv))
    # print(np.shape(nfv_star),np.shape(ifv))

    all_feasible_region = (nfv_star & ifv).astype(np.uint8) # get intersection of nfv* and ifv


    # build the stucture element for multi-connectivity check
    st = np.zeros((3,3,3), dtype=np.uint8)

    st[1,1,1] = 1
    st[0,1,1] = st[2,1,1] = 1  # Ãƒâ€šÃ‚Â±x
    st[1,0,1] = st[1,2,1] = 1  # Ãƒâ€šÃ‚Â±y
    st[1,1,0] = st[1,1,2] = 1  # Ãƒâ€šÃ‚Â±z

    # aabb  = ongoing_info["aabb"]
    aabb_x, aabb_y, aabb_z = aabb_rotate(ongoing_info["aabb"],ongoing_info["orientation"])

    # create a larger container 
    # W_new, L_new, H_new = container_size
    # H_new = H_new + aabb_z
    
    # top_mask = np.zeros((W_new, L_new, H_new), dtype=bool)
    # top_mask[:, :, container_size[2]-1] = True

    # =========================================================
    # Using binary_propagation, potentially quicker
    top_mask = np.zeros(container_size, dtype=bool)
    entry_z = container_size[2] - aabb_z
    if entry_z < 0:
        return False
    top_mask[:, :, entry_z] = True

    seeds = top_mask & all_feasible_region

    # binary floodingÃƒÂ¯Ã‚Â¼Ã…â€™ when it reach 0, it will stop
    reachable = binary_propagation(input=seeds, structure=st, mask=all_feasible_region)
   
    if not reachable.any():  
        return False
    
    accessible_block = reachable.astype(np.uint8)

    return accessible_block

    # =========================================================
    # # multi connectivity check to separate all components.
    # labeled, num = label(all_feasible_region, structure=st)
    # accessible_block = np.zeros(container_size, dtype=np.uint8))

    # for i in range(1,num+1):
            
    #     mask_k = (labeled == k)

    #     # allows a accessible route from the top of the container
    #     if (mask_k[:, :, container_size[2]- aabb[2] - 1]).any():
    #         accessible_block |= mask_k.astype(np.uint8)

    #     else: 
    #         pass 


# @profile

def get_feasible_boundary_rigorous_acces(fixed, fixed_info, ongoing_info, container_size, container_type, nfv_pool, ifv_pool, flag_NFV_POOL):
    # new function for a more rigorous accessibility check 
    
    L, W, H = container_size

    x1, y1, z1 = aabb_rotate(ongoing_info["aabb"],ongoing_info["orientation"])

    H_larger =  H + z1 - 1

    if flag_NFV_POOL:
        nfv_original = nfv_pool.layout_nfv(fixed_info, ongoing_info, container_size)
    else:
        bounds = get_bounding_box_njit_translation(fixed)
        # Dilation also needs collisions just outside the feasible placement box.
        nfv_original = get_nfv_gpu(fixed, ongoing_info["array"], container_size, bounds)

    nfv_larger = np.pad(nfv_original, (
                            (0, 0),  
                            (0, 0),  
                            (0, H_larger - H)  # change Z only
                        ))
    # print("nfv shape", np.shape(nfv))


    if np.all(nfv_original == 0) == True: 
        # if can't get a nfv
        # return None directly
        return False
    
    else: 

        # check_ifv1 = time.time()
        # ifv = get_ifv(ongoing_info, container_size, container_type)

        # print("main function", (L, W, H_larger))
        if container_type == "cylinder": 

            ifv_larger = ifv_pool.retrieve_ifv(ongoing_info, (L, W, H_larger), container_type)

        elif container_type == "cube": 

            available_x = max(0, L - x1 + 1)
            available_y = max(0, W - y1 + 1)
            available_z = max(0, H_larger - z1 + 1)

            ifv_larger = np.zeros((L,W,H_larger), dtype=np.uint8)
            ifv_larger[:available_x, :available_y, :available_z] += 1

        ifv_original = ifv_pool.retrieve_ifv(ongoing_info, container_size, container_type)

        #check_ifv2 = time.time()
        
        #print("ifv cost", check_ifv2 - check_ifv1)
        
        structure = np.ones((3, 3, 3), dtype=bool)
        dilated_voxel = binary_dilation(nfv_original, structure)   
        shell =  dilated_voxel ^ ifv_original
        intersection = np.logical_and(shell, ifv_original).astype(int)
        
        if np.all(intersection < 0.5):
             # if there is no intersection, no feasible positions 
            return False
        
        accessible_region = accessibility_check(ongoing_info, nfv_larger, ifv_larger, (L,W, H_larger))

        if type(accessible_region) == bool:
            return False
        
        else: 
            _intersection = accessible_region[:,:,:H] & intersection


            if not _intersection.any():  
                return False

            return _intersection
        
        #check2 = time.time()
        #print("FR costs,", check2 - check1)
        # visualize_single_object(intersection,np.shape(intersection))

def get_feasible_boundary(fixed, fixed_info, ongoing_info, container_size, container_type, nfv_pool, ifv_pool, flag_NFV_POOL, _accessible_check):
    
    """_summary_
    
    get a hollow alternative packing area 
    NFV is an *infeasible region*
    NFV* is the supplement of NFV in container 
    (NFV* ÃƒÂ¢Ã‹â€ Ã‚Â© ifv) ÃƒÂ¢Ã‹â€ Ã‚Â© bounding_box of fixed object (this is because we only pack the reference voxel in the bounding box)
    
    Args:
        fixed (_type_): a list containing, they are INFO
        ongoing (_type_): _description_
        container_size (_type_): _description_

    Returns:
        _type_: _description_
    """
    
    # structure of object_info_total
    # =======================================================================================
    # key --      value                     --    value example
    # =======================================================================================
    # "array"     -- current 3D binary array        --    np.array((0 0 0),(1,1,1)...) (np array)     
    # "translation"     -- translation (for retrieve nfv) --    (11,13,67) (tuple)
    # "orientation"     -- orientation (for retrieve nfv) --    "x_180" (string)
    # "bin_position"     -- bin position                   --    5 (6 th bin) (int)
    # "volume"     -- volume after filling holes     --    800 (int)
    # "radio"     -- radioactivity                  --    1100 (float)
    # "piece_type"     -- piece type (for retrieve nfv)  --    777 (a number represents a group of item) (int)
    # =======================================================================================
    # call_nfv_gpu_time = 0
    # overall_nfv_time = 0

    # ============================================================
    # binary_dilation(NFV) - NFV ÃƒÂ¢Ã‹â€ Ã‚Â© ifv) ÃƒÂ¢Ã‹â€ Ã‚Â© bounding_box
    if flag_NFV_POOL:
        nfv = nfv_pool.layout_nfv(fixed_info, ongoing_info, container_size)
    else:
        bounds = get_bounding_box_njit_translation(fixed)
        nfv = get_nfv_gpu(fixed, ongoing_info["array"], container_size, bounds)
    # check_nfv_1 = time.time()

    # call_nfv_gpu_time += 1
    # # overall_nfv_time += (check_nfv_1-check_nfv_0)

    # #print("nfv cost", (check_nfv-check1))
    
    if np.all(nfv == 0) == True: 
        # if can't get a nfv
        # return None directly
        return False
    
    
    # nfv and ifv must share the same size
    # get the posisble alternative of packing position
    # maybe choose the 8 vertices of feasible boundary
    
    else: 

        #check_ifv1 = time.time()
        # ifv = get_ifv(ongoing_info, container_size, container_type)
        ifv = ifv_pool.retrieve_ifv(ongoing_info, container_size, container_type)

        #check_ifv2 = time.time()
        
        #print("ifv cost", check_ifv2 - check_ifv1)
        
        structure = ball(1)
        # structure = np.ones((3, 3, 3), dtype=bool)
        dilated_voxel = binary_dilation(nfv, structure)
        
        tem =  dilated_voxel ^ nfv
        
        intersection = np.logical_and(tem, ifv).astype(int)
        
        if np.all(intersection < 0.5): # if there is no intersection 
           #  print("No intersection found between the complement of NFV and IFV.")
            #check2 = time.time()
            #print("FR costs,", check2 - check1)
            return False
        
        if _accessible_check == True: 
            # fill the hole in the nfv which means we don't consider packing items in another larger item
            # nfv = binary_fill_holes(nfv)
            accessible_region = accessibility_check(ongoing_info, nfv, ifv, container_size)

            if type(accessible_region) == bool:
                return False
            
            else: 
                _intersection = accessible_region & intersection
                
                if not _intersection.any():  
                    return False

                return _intersection
        #check2 = time.time()
        #print("FR costs,", check2 - check1)
        # visualize_single_object(intersection,np.shape(intersection))

        # exit(-1)
        return intersection
    # ============================================================

def read_binvox_file(filepath, container_size):
    with open(filepath, 'rb') as f:
        model = binvox_rw.read_as_3d_array(f)  # read binvox data as a 3D array
    data = model.data   
    ready_data = pre_normalised_object(data,container_size)
    
    return ready_data# this is a bool array

def get_bounding_box(shapes):

    coords = np.argwhere(shapes == 1)
    
    if coords.shape[0] == 0:  
        return 0, 0, 0
    
    min_x, min_y, min_z = np.min(coords, axis=0)
    max_x, max_y, max_z = np.max(coords, axis=0)

    delta_x = max_x - min_x + 1
    delta_y = max_y - min_y + 1
    delta_z = max_z - min_z + 1
    
    return delta_x, delta_y, delta_z


def normalised(data):
    # Move the reference point of the object to (0,0,0) 
    # reference is the bottom backc voxel of a voxelised object
    
    x,y,z = np.where(data == 1)
    x_normal = np.min(x)
    y_normal = np.min(y)
    z_normal = np.min(z)

    data = translate_voxel_quick(data,(-x_normal,-y_normal,-z_normal))

    return data 

def translate_voxel_quick(arr, shift):
    """
    Translate a 3D binary array without wrap-around.
    
    Parameters:
        arr (np.ndarray): 3D binary array (0/1).
        shift (tuple of int): (dx, dy, dz), translation offsets.
    
    Returns:
        np.ndarray: Translated array with out-of-bound parts truncated.
    """
    assert arr.ndim == 3, "Input must be a 3D array."
    x, y, z = arr.shape
    dx, dy, dz = shift

    result = np.zeros_like(arr)

    z_src_start = max(0, -dz)
    z_src_end   = min(z, z - dz)
    y_src_start = max(0, -dy)
    y_src_end   = min(y, y - dy)
    x_src_start = max(0, -dx)
    x_src_end   = min(x, x - dx)
    
    z_dst_start = max(0, dz)
    z_dst_end   = min(z, z + dz)
    y_dst_start = max(0, dy)
    y_dst_end   = min(y, y + dy)
    x_dst_start = max(0, dx)
    x_dst_end   = min(x, x + dx)

    result[x_dst_start:x_dst_end,
           y_dst_start:y_dst_end,
           z_dst_start:z_dst_end] = arr[x_src_start:x_src_end,
                                        y_src_start:y_src_end,
                                        z_src_start:z_src_end]
    return result


def translate_voxel_roll(voxel_data, steps):
    # tem = []
    # # Use np.roll to shift the array; shift is (x, y, z) displacement
    # for each_step in steps:
    #     tem.append(-each_step)
    
    translated_data = np.roll(voxel_data, shift=steps, axis=(0, 1, 2))
    

    return translated_data

def axes_for_degree(orientation, degree):
    # Compound labels encode a sequence of positive quarter turns, e.g. xy_90.
    return [axis for axis in orientation[1] if len(axis) == 1 or degree == 90]


def orientation_options():
    """Return the CA degree/axis configuration and matching ILS labels."""
    axes = list("xyz")
    options = ([0, 90, 180, 270], axes)
    labels = ["x_0"] + [f"{a}_{d}" for d in options[0][1:] for a in axes]
    seen = {NFV_POOL._rotation(label).tobytes() for label in labels}
    # Traverse the rotation group using x, y and z quarter turns.
    queue = [""]
    visited = set()
    for word in queue:
        for axis in "xyz":
            candidate = word + axis
            label = candidate + "_90"
            key = NFV_POOL._rotation(label).tobytes()
            if key in visited:
                continue
            visited.add(key)
            queue.append(candidate)
            if key not in seen:
                seen.add(key)
                axes.append(candidate)
                labels.append(label)
    return options, labels


def rotate_voxel(voxel_data, angle, rotate_axes):
    if angle == 0:
        return voxel_data
    for axis in rotate_axes:
        voxel_data = np.rot90(voxel_data, int(angle) // 90, axes=NFV_POOL.planes[axis])
    return normalised(voxel_data)


def add_more_space(data,space_length):
    # add space_length in three dimensions
    # it defines the size of container 
    padded_data = np.pad(data, pad_width=space_length, mode='constant', constant_values=0)
    return padded_data


def get_max_translation(shapes):   
    # calculate the max(x,y,z) of a shape can move
    
    x,y,z = np.where (shapes == 1)
    
    max_x = len(shapes[0]) 
    max_y = len(shapes[1]) 
    max_z = len(shapes[2]) 
    
    delta_x = max_x - np.max(x) 
    delta_y = max_y - np.max(y) 
    delta_z = max_z - np.max(z)
    
    return delta_x,delta_y,delta_z

def pre_normalised_object(data, dimension):
    
    # Need to translate to the original point, not default anymore
    data = normalised(data)

    pad_x_before, pad_x_after = 0, max(dimension[0] - data.shape[0], 0)
    pad_y_before, pad_y_after = 0, max(dimension[1] - data.shape[1], 0)
    pad_z_before, pad_z_after = 0, max(dimension[2] - data.shape[2], 0)

    # extend the insufficient dimension
    normal_data = np.pad(
                    data,
                    pad_width= ((pad_x_before, pad_x_after), 
                                (pad_y_before, pad_y_after), 
                                (pad_z_before, pad_z_after)),
                    mode='constant',
                    constant_values=0)
    

    # tailor the size to the shape of container
    tailored_data = normal_data[
         : dimension[0],
         : dimension[1],
         : dimension[2]
    ]

    return tailored_data
 

# def pre_get_nfv(fixed, ongoing):
#     # nfv is unavailable region
    
#     # container_size = (66,66,66)
    
#     x1,y1,z1 = get_bounding_box(fixed) 
#     x2,y2,z2 = get_bounding_box(ongoing)
    
#     dimension = (x1+2*x2,
#                  y1+2*y2,
#                  z1+2*z2)
    
#     # print(dimension)
    
    
#     normal_fixed = pre_normalised_object(fixed,dimension)
#     normal_ongoing = pre_normalised_object(ongoing,dimension)
    
#     translated_fixed = translate_voxel(normal_fixed,(x2,y2,z2))

#     NFV = np.zeros(dimension, dtype=int)
    
#     for each_x in range(x2+x1):
#         for each_y in range(y2+y1):
#             for each_z in range(z2+z1):
#                 # test any voxels in the FEASIBLE AREA!!! 
#                 # CANNOT MOVE OUT OF THE RANGE OF ARRAY
                
#                 translated_ongoing = translate_voxel(normal_ongoing,(each_x,each_y,each_z))
                
#                 test = translated_fixed + translated_ongoing
                
#                 # test if there is any voxel > 1.5, which is 2                 
#                 if np.any(test >= 1.5) == False:
#                     # if any voxels are overlapped 
                    
#                     NFV[each_x,each_y,each_z] += 1

                    
#                 # else: 
#                 #     print(f"Shapes are overlapped when it move to ({each_x},{each_y},{each_z})")
                     
#     return NFV

def get_max_translation(shapes):   
    # calculate the max(x,y,z) of a shape can move
    
    x,y,z = np.where (shapes == 1)
    
    max_x = len(shapes[0]) 
    max_y = len(shapes[1]) 
    max_z = len(shapes[2]) 
    
    delta_x = max_x - np.max(x) 
    delta_y = max_y - np.max(y) 
    delta_z = max_z - np.max(z)
    
    return delta_x,delta_y,delta_z

def get_bounding_box_np(shapes: np.ndarray):
    """
   get the bounding box, quicker way
    """
    xs, ys, zs = np.where(shapes)       
    if xs.size == 0:                    
        return 0, 0, 0
    return (xs.max() - xs.min() + 1,
            ys.max() - ys.min() + 1,
            zs.max() - zs.min() + 1)

@njit
def get_bounding_box_njit_translation(shapes):
    """
   get the bounding box 
    """
    x_vals, y_vals, z_vals = np.nonzero(shapes)  
    
    max_x = max(x_vals)
    max_y = max(y_vals)
    max_z = max(z_vals)

    return max_x + 1, max_y + 1, max_z  + 1

# @njit
# def get_bounding_box_njit_itself(shapes):
#     """
#    get the bounding box 
#     """
#     x_vals, y_vals, z_vals = np.nonzero(shapes)  

#     if len(x_vals) == 0: 
#         return 0, 0, 0
    
#     min_x, max_x = min(x_vals), max(x_vals)
#     min_y, max_y = min(y_vals), max(y_vals)
#     min_z, max_z = min(z_vals), max(z_vals)

#     return max_x - min_x  + 1, max_y - min_y + 1, max_z - min_z + 1

@njit
def get_max_translation_njit(shapes):
    """
    max allowable translation in the container
    """
    max_x, max_y, max_z = shapes.shape 
    x_vals, y_vals, z_vals = np.nonzero(shapes) 

    if len(x_vals) == 0:
        return 0, 0, 0
    
    max_x_shape, max_y_shape, max_z_shape = x_vals[0], y_vals[0], z_vals[0]

    for i in range(len(x_vals)):
        if x_vals[i] > max_x_shape:
            max_x_shape = x_vals[i]
        if y_vals[i] > max_y_shape:
            max_y_shape = y_vals[i]
        if z_vals[i] > max_z_shape:
            max_z_shape = z_vals[i]

    delta_x = max_x - max_x_shape
    delta_y = max_y - max_y_shape 
    delta_z = max_z - max_z_shape 

    return delta_x, delta_y, delta_z


def get_nfv_gpu(fixed, ongoing, dimension, calculations):
    """_summary_

    Args:
        fixed (_type_): fixed object info
        ongoing (_type_): ongoing object info

        dimension (_type_): NFV array size, nothing about the bin size
        calculations (_type_): this indicates the calculation region of NFV

    Returns:
        _type_: _description_
    """
    
    # try:
    #     cuda.select_device(0)
    #     _ = cuda.current_context()

    # except Exception as e:
    #     raise RuntimeError(f"CUDA init failed: {e}")
    
    # L_bc, W_bc, H_bc = get_bounding_box_njit_translation(fixed)
    # max_x, max_y, max_z = get_max_translation_njit(ongoing) 
    
    # range_x = min(max_x, L_bc)
    # range_y = min(max_y, W_bc)
    # range_z = min(max_z, H_bc)

    range_x = calculations[0]
    range_y = calculations[1]
    range_z = calculations[2]

    fixed = np.ascontiguousarray(fixed) 
    fixed_gpu = cuda.to_device(fixed)

    
    # ongoing_gpu = cuda.to_device(ongoing)
    
    NFP = np.zeros(dimension, dtype=np.int8)
    NFP_gpu = cuda.to_device(NFP)
    
    # NFP_gpu = cuda.device_array(dimension, dtype=np.int32)
    # threads_per_block = (8, 8, 4)  # 256 THREADS
    
    # blocks_per_grid = (
    #     (range_x + threads_per_block[0] - 1) // threads_per_block[0],
    #     (range_y + threads_per_block[1] - 1) // threads_per_block[1],
    #     (range_z + threads_per_block[2] - 1) // threads_per_block[2]
    # )
    
    # threads_per_block = (8, 8, 8) # block 8x8x8 thread
    
    # blocks_per_grid = (
    #                 (range_x + 7) // 8,
    #                 (range_y + 7) // 8,
    #                 (range_z + 7) // 8
    # )
    
    threads_per_block = (8, 8, 8)
    
    blocks_per_grid = (
        max((range_x + threads_per_block[0] - 1) // threads_per_block[0], 8),
        max((range_y + threads_per_block[1] - 1) // threads_per_block[1], 8),
        max((range_z + threads_per_block[2] - 1) // threads_per_block[2], 4)
    )
    
    num_voxels_ongoing = np.count_nonzero(ongoing)

    ongoing_indices = np.column_stack(np.nonzero(ongoing)).astype(np.int32)
    # ongoing_indices = np.ascontiguousarray(ongoing_indices) 
    
    ongoing_gpu = cuda.to_device(ongoing_indices)
    
    get_nfv_cuda[blocks_per_grid, threads_per_block](fixed_gpu, ongoing_gpu, NFP_gpu,
                                                     range_x, range_y, range_z, num_voxels_ongoing)
    
    cuda.synchronize() 
    
    return NFP_gpu.copy_to_host()
    

@cuda.jit
def get_nfv_cuda(fixed, ongoing, NFP_gpu, range_x, range_y, range_z, num_voxels):
    
    """
    get nfv by cuda (gpu)
    """
    
    x_shift, y_shift, z_shift = cuda.grid(3)

    
    if x_shift >= range_x or y_shift >= range_y or z_shift >= range_z:
       # print(x_shift, y_shift, z_shift)
        return
    
    shape_x, shape_y, shape_z = fixed.shape  
    
    # calculate translation
    overlap = False
    
    for i in range(num_voxels):
        vx = ongoing[i, 0] + x_shift
        vy = ongoing[i, 1] + y_shift
        vz = ongoing[i, 2] + z_shift
        
        if vx >= shape_x or vy >= shape_y or vz >= shape_z:
            continue
        
        if fixed[vx, vy, vz] == 1:
            overlap = True
            break

    if overlap:
        NFP_gpu[x_shift, y_shift, z_shift] = 1


# def pre_get_nfv_gpu(fixed, ongoing, container_size):
#     # =============================================
#     # x1,y1,z1 = get_bounding_box(fixed) 
#     # x2,y2,z2 = get_bounding_box(ongoing)
    
#     # dimension is for ensuring the size of array


#     L_f, W_f, H_f = get_bounding_box_njit_translation(fixed)
#     L_m, W_m, H_m = get_bounding_box_njit_translation(ongoing)

#     dimension = (L_f + 2 * L_m,
#                  W_f + 2 * W_m,
#                  H_f + 2 * H_m)

#     normal_fixed = pre_normalised_object(fixed,dimension)
#     normal_ongoing = pre_normalised_object(ongoing,dimension)
    
#     translated_fixed = translate_voxel(normal_fixed,(L_m, W_m, H_m))
    
#     range_x = L_f + L_m
#     range_y = W_f + W_m
#     range_z = H_f + H_m
    
#     fixed = np.ascontiguousarray(normal_fixed) 
#     fixed_gpu = cuda.to_device(fixed)
    
#     NFV = np.zeros(dimension, dtype=int)
#     NFP_gpu = cuda.to_device(NFP)
    
#     threads_per_block = (8, 8, 4)
    
#     blocks_per_grid = (
#         max((range_x + threads_per_block[0] - 1) // threads_per_block[0], 8),
#         max((range_y + threads_per_block[1] - 1) // threads_per_block[1], 8),
#         max((range_z + threads_per_block[2] - 1) // threads_per_block[2], 4)
#     )
    
#     num_voxels_ongoing = np.count_nonzero(normal_ongoing)

#     ongoing_indices = np.column_stack(np.nonzero(normal_ongoing)).astype(np.int32)
    
#     ongoing_gpu = cuda.to_device(ongoing_indices)
    
#     get_nfv_cuda[blocks_per_grid, threads_per_block](fixed_gpu, ongoing_gpu, NFP_gpu,
#                                                      range_x, range_y, range_z, num_voxels_ongoing)
    
#     cuda.synchronize() 
    
#     NFP = NFP_gpu.copy_to_host()
    
#     return NFP
    

@cuda.jit
def get_nfv_cuda(fixed, ongoing, NFP_gpu, range_x, range_y, range_z, num_voxels):
    
    """
    get nfv by cuda (gpu)
    """
    
    x_shift, y_shift, z_shift = cuda.grid(3)

    
    if x_shift >= range_x or y_shift >= range_y or z_shift >= range_z:
       # print(x_shift, y_shift, z_shift)
        return
    
    shape_x, shape_y, shape_z = fixed.shape  
    
    # calculate translation
    overlap = False
    
    for i in range(num_voxels):
        vx = ongoing[i, 0] + x_shift
        vy = ongoing[i, 1] + y_shift
        vz = ongoing[i, 2] + z_shift
        
        if vx >= shape_x or vy >= shape_y or vz >= shape_z:
            continue
        
        if fixed[vx, vy, vz] == 1:
            overlap = True
            break

    if overlap:
        NFP_gpu[x_shift, y_shift, z_shift] = 1


def vertical_only_accessibility_check(next_piece, bin_position, topos_layout, container_size):
    """_summary_
    
    To check if the current packing position is physically reachable, by pulling the item vertically, 
    and see if any overlap is detected. 

    Args:
        next_piece (3D np array): the ongoing piece after transformation.
        bin_position (int): number of bin
        topos_layout (3D np array): before update
        container_size (tuple): (x,y,z) 
        
    Returns:
        bool: True is an acceptable position, False is an unreachable posiition.
        
    """
    indices = np.argwhere(next_piece == 1)
    height = np.max(indices[2], axis=0)
    
    max_test_distance = container_size[2] - height # to decide the max distance of vertical move of this object 
    
    test_step = 1
    
    stop = False
    
    while stop == False: 
        next_piece = translate_voxel_quick(next_piece,(0,0,test_step))
        check = next_piece + topos_layout[bin_position]
        
        non_overlap = np.all(check < 1.5) # if all cells of matrix are 0 or 1, means no overlap
        
        if non_overlap == True: 
            height += test_step
            
        else:
            # if any overlap is detected during the testing process, it is not vertically reachable
            return False
        
        if height > max_test_distance:
            # if it has exceeded the container boundary, stop
            stop = True
            
        else:
            pass
            
        
    return True

def voxel_to_mesh3d(x, y, z):
    "transfer voxel to mesh for visualisation"
    vertices = []
    faces = []
    for xi, yi, zi in zip(x, y, z):
        # 8 vertices of cube
        v = [
            [xi, yi, zi],
            [xi + 1, yi, zi],
            [xi + 1, yi + 1, zi],
            [xi, yi + 1, zi],
            [xi, yi, zi + 1],
            [xi + 1, yi, zi + 1],
            [xi + 1, yi + 1, zi + 1],
            [xi, yi + 1, zi + 1],
        ]
        idx = len(vertices)
        vertices.extend(v)
        # 12 triangle faces of cube
        cube_faces = [
            [0, 1, 2], [0, 2, 3],
            [4, 5, 6], [4, 6, 7],
            [0, 1, 5], [0, 5, 4],
            [2, 3, 7], [2, 7, 6],
            [1, 2, 6], [1, 6, 5],
            [0, 3, 7], [0, 7, 4],
        ]
        for f in cube_faces:
            faces.append([idx + i for i in f])
    verts = np.array(vertices)
    faces = np.array(faces)
    return verts[:, 0], verts[:, 1], verts[:, 2], faces[:, 0], faces[:, 1], faces[:, 2]

def get_n_colors(n, colorscale='Turbo'):

    return sample_colorscale(colorscale, [i / max(1, n - 1) for i in range(n)])

def save_voxel_model(voxel_data, container_size, container_shape, result_list, pieces_order, save_path, save_type):
    
    num_containers = len(voxel_data)
    n_pieces = max(max(row) for row in pieces_order) + 1
    color_list = get_n_colors(n_pieces, colorscale='Turbo')
    legend_added_set = set()
    
    max_cols = 3
    rows = math.ceil(num_containers / max_cols)
    cols = min(num_containers, max_cols)
    
    fig = make_subplots(rows=rows, cols=cols, specs=[[{'type': 'scatter3d'}] * cols for _ in range(rows)])
    
    annotations = []
    
    # print(np.shape(voxel_data))
    which_piece = 0
    
    for i, each_container in enumerate(voxel_data):
        
        # color = f"rgb({np.random.randint(0, 256)}, {np.random.randint(0, 256)}, {np.random.randint(0, 256)})"
        
        row = i // max_cols + 1
        col = i % max_cols + 1
        
        which_piece_this_bin = 0
        for each_shape in each_container:
            
            x,y,z = np.where(each_shape == 1)
            
            
            # Use Scatter3D
            # fig.add_trace(
            #     go.Scatter3D(x=x, y=y, z=z,
            #                 mode='markers',
            #                 marker=dict(
            #                     size=5,              # set the size of voxel
            #                     symbol='square',
            #                     color=f"rgb({np.random.randint(0, 256)}, {np.random.randint(0, 256)}, {np.random.randint(0, 256)})",        # set the color
            #                     opacity=0.7          # transparence
            #             )
            #         ),
            #         row = row, col = col
            #     )
            
            # transfer to mesh
            xv, yv, zv, _i, _j, _k = voxel_to_mesh3d(x, y, z)
            
            piece_id = pieces_order[i][which_piece_this_bin]
            color = color_list[piece_id]
            
            show_legend = piece_id not in legend_added_set
            
            if show_legend:
                legend_added_set.add(piece_id)
                
            fig.add_trace(
                go.Mesh3d(
                    x=xv, y=yv, z=zv,
                    i=_i, j=_j, k=_k,
                    opacity=0.6,
                    color=color,
                    name = f"piece {which_piece}",
                    showlegend=show_legend,
                    lighting=dict(ambient=0.2, diffuse=0.8, roughness=0.5, specular=0.6),
                    lightposition=dict(x=100, y=200, z=0)
                ),
                row=row, col=col
            )
            
            which_piece_this_bin += 1
            which_piece += 1
            
        if container_shape == "cylinder":
            # add clinder bondary of container
            
            cylinder_radius = container_size[0]/2
            cylinder_height = container_size[2]
            
            center_x = container_size[0] / 2
            center_y = container_size[0] / 2
            
            theta = np.linspace(0, 2 * np.pi, 100)  
            x_side = np.concatenate([cylinder_radius * np.cos(theta) + center_x, cylinder_radius * np.cos(theta) + center_x])
            y_side = np.concatenate([cylinder_radius * np.sin(theta) + center_y, cylinder_radius * np.sin(theta) + center_y])
            z_side = np.concatenate([np.zeros_like(theta), np.ones_like(theta) * cylinder_height])

            faces = []
            num_points = len(theta)
            for j in range(num_points - 1):
                faces.extend([
                    [j, j + 1, j + num_points], 
                    [j + 1, j + num_points + 1, j + num_points]
                ])
            
            faces = np.array(faces).T  
            
            fig.add_trace(
                go.Mesh3d(
                    x=x_side, y=y_side, z=z_side,
                    i=faces[0], j=faces[1], k=faces[2],
                    color="rgba(0, 0, 255, 0.3)", 
                    opacity=0.3
                ),
                row=row, col=col
            )
            
        # For adding numeric data
        labels = ["BinsUsed", "U", "U_star", "Time"]
        info_text = '<br>'.join([f"{label}: {value:.5f}" if isinstance(value, float) else f"{label}: {value}"
                                for label, value in zip(labels, result_list)])
        
        if i == len(voxel_data) - 1:
            
            annotations.append(
                dict(
                    xref="paper",
                    yref="paper",
                    x=(col - 1 + 0.95) / cols,  
                    y=(rows - row + 0.05) / rows,
                    xanchor='right',
                    yanchor='bottom',
                    text=info_text,
                    showarrow=False,
                    font=dict(size=12, color="black"),
                    align="left",
                    bgcolor="rgba(255,255,255,0.8)",
                    bordercolor="black",
                    borderwidth=1
                )
            )
    
    for i in range(1, rows + 1):
        for j in range(1, cols + 1):
            fig.update_scenes(
                dict(
                    aspectmode='cube',
                    xaxis=dict(nticks=10, range=[0, container_size[0]]),
                    yaxis=dict(nticks=10, range=[0, container_size[1]]),
                    zaxis=dict(nticks=10, range=[0, container_size[2]])
                ), row=i, col=j
            )
            
    # for lighting and camera       
    fig.update_layout(
        scene=dict(
            camera=dict(eye=dict(x=1.6, y=1.6, z=1.2)),
            aspectmode='cube'
        ),
        margin=dict(l=0, r=0, b=0, t=40),
        title_text="3D Packing Results",
        annotations=annotations
        )
    
    
    try:
        if save_type == "html":
            fig.write_html(save_path + ".html")
            
        elif save_type in ["png", "jpg", "pdf", "svg"]:
            subplot_width = 800
            subplot_height = 700
            width = subplot_width * cols
            height = subplot_height * rows
            fig.write_image(save_path + f".{save_type}", width=width, height=height)

        else:
            raise ValueError("Unsupported save_type. Use 'html', 'png', etc.")
        
    except Exception as e:
        print(f"Failed to save {save_path}: {e}")
        



# def quick_nfv_njit(position_bin, topos_layout, ongoing, container_size, container_shape, _accessible_check):
#     # _accessible_check = True
    
#     fr = get_feasible_boundary(topos_layout[position_bin], ongoing, container_size, container_shape, _accessible_check)
    
#     if type(fr) == bool: 
#         # if can't get a nfv
#         # return None directly
#         return False
    
#     else:        
#         return find_best_voxel(fr)

# @njit
# def find_best_voxel(fr):

#     for z in range(fr.shape[2]):
#         for y in range(fr.shape[1]):
#             for x in range(fr.shape[0]):
#                 if fr[x, y, z] == 1:
#                     return (x,y,z)

# def pre_get_nfv(fixed, ongoing):
#     # nfv is unavailable region
    
#     # container_size = (66,66,66)
    
#     x1,y1,z1 = get_bounding_box(fixed) 
#     x2,y2,z2 = get_bounding_box(ongoing)
    
#     dimension = (x1+2*x2,
#                  y1+2*y2,
#                  z1+2*z2)
    
#     normal_fixed = pre_normalised_object(fixed,dimension)
#     normal_ongoing = pre_normalised_object(ongoing,dimension)
    
#     translated_fixed = translate_voxel(normal_fixed,(x2,y2,z2))

#     NFV = np.zeros(dimension, dtype=int)
    
#     for each_x in range(x2+x1):
#         for each_y in range(y2+y1):
#             for each_z in range(z2+z1):
#                 # test any voxels in the FEASIBLE AREA!!! 
#                 # CANNOT MOVE OUT OF THE RANGE OF ARRAY
                
#                 translated_ongoing = translate_voxel(normal_ongoing,(each_x,each_y,each_z))
                
#                 test = translated_fixed + translated_ongoing
                
#                 # test if there is any voxel > 1.5, which is 2                 
#                 if np.any(test >= 1.5) == False:
#                     # if any voxels are overlapped 
                    
#                     NFV[each_x,each_y,each_z] += 1

                    
#                 # else: 
#                 #     print(f"Shapes are overlapped when it move to ({each_x},{each_y},{each_z})")
                     
#     return NFV


def visualize_single_object(voxel_data, container_size):
    
    size = container_size
    fig = go.Figure()

    x,y,z = np.where(voxel_data == 1)
    
    fig.add_trace(go.Scatter3d(x=x, y=y, z=z,
                                    mode='markers',
                                    marker=dict(
                                    size=10,              # set the size of voxel
                                    symbol='square',
                                    color=f"rgb({np.random.randint(0, 256)}, {np.random.randint(0, 256)}, {np.random.randint(0, 256)})",        # set the color
                                    opacity=0.7          # transparence
                                  )))
    
    max_size = max(container_size)
    aspect_ratio = dict(
        x=container_size[0] / max_size,
        y=container_size[1] / max_size,
        z=container_size[2] / max_size
    )
    fig.update_layout(
        scene=dict(aspectmode='manual',
                   aspectratio=aspect_ratio,
            xaxis=dict(nticks=10, range=[0, size[0]]),
            yaxis=dict(nticks=10, range=[0, size[1]]),
            zaxis=dict(nticks=10, range=[0, size[2]])
        ),
        title="3D Voxel Visualization",
        width=1000,   # size of picture
        height=1000,
        margin=dict(r=20, l=10, b=10, t=10)
    )
    
    fig.show()


def aabb_rotate(original_aabb, new_orien):
    order = np.abs(NFV_POOL._rotation(new_orien)).argmax(axis=1)
    return tuple(original_aabb[i] for i in order)
