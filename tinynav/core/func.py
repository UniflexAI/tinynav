from async_lru import alru_cache
from functools import wraps, lru_cache
from collections import OrderedDict
import numpy as np
from numba import njit
import hashlib


LARGE_THRESHOLD = 10_000   # if array.size > this → partial hash
STEP = 10                  # hash 1/10 of elements

def _hash_ndarray(a: np.ndarray):
    """
    Fast hashing strategy:
      - full hash if array has <= 10k elements
      - partial hash (1/10 sampling) if larger
    Ensures the buffer we give to memoryview is C-contiguous.
    """
    a_c = np.ascontiguousarray(a)

    if a_c.size > LARGE_THRESHOLD:
        # Partial: 1/10 of elements, then force that small slice contiguous
        sampled = np.ascontiguousarray(a_c.ravel()[::STEP])
        view = memoryview(sampled)
        mode = STEP    # include mode so keys differ if strategy changes
    else:
        # Small arrays: hash entire contiguous buffer
        view = memoryview(a_c)
        mode = 1       # full hash

    digest = hashlib.sha1(view).digest()
    return (a_c.shape, str(a_c.dtype), mode, digest)


def _make_hash_key(args, kwargs):
    """
    Build a hashable key assuming:
      - args may contain numpy arrays but not nested lists/tuples/dicts
      - kwargs same assumption
    """
    key_args = tuple(
        _hash_ndarray(x) if isinstance(x, np.ndarray) else x
        for x in args
    )

    key_kwargs = tuple(
        sorted(
            (k, _hash_ndarray(v) if isinstance(v, np.ndarray) else v)
            for k, v in kwargs.items()
        )
    )

    return (key_args, key_kwargs)


def alru_cache_numpy(maxsize=128, **alru_kwargs):
    """
    Async LRU cache that supports numpy arrays,
    using the hashing rules above.
    """
    def decorator(func):
        # Stores hash_key → (real args, real kwargs)
        # OrderedDict maintains insertion order for cleanup to avoid memory leak
        cache_store = OrderedDict()

        @alru_cache(maxsize=maxsize, **alru_kwargs)
        async def _cached(hash_key):
            real_args, real_kwargs = cache_store[hash_key]
            cache_store.move_to_end(hash_key)
            return await func(*real_args, **real_kwargs)

        @wraps(func)
        async def wrapper(*args, **kwargs):
            hash_key = _make_hash_key(args, kwargs)
            remove_keys = [
                k
                for k in cache_store.keys() if k not in _cached._LRUCacheWrapper__cache.keys()
            ]
            for k in remove_keys:
                del cache_store[k]

            if hash_key not in cache_store:
                cache_store[hash_key] = (args, kwargs)

                if len(cache_store) > maxsize * 2:
                    to_remove = len(cache_store) - maxsize
                    for _ in range(to_remove):
                        cache_store.popitem(last=False)

            return await _cached(hash_key)

        def cache_clear():
            cache_store.clear()
            return _cached.cache_clear()

        wrapper.cache_info = _cached.cache_info
        wrapper.cache_clear = cache_clear
        return wrapper

    return decorator

def lru_cache_numpy(maxsize=128, **lru_kwargs):
    """
    LRU cache for functions with numpy array arguments.
    """
    def decorator(func):
        # Stores hash_key → (real args, real kwargs)
        cache_store = OrderedDict()

        @lru_cache(maxsize=maxsize, **lru_kwargs)
        def _cached(hash_key):
            real_args, real_kwargs = cache_store[hash_key]
            cache_store.move_to_end(hash_key)
            return func(*real_args, **real_kwargs)

        @wraps(func)
        def wrapper(*args, **kwargs):
            hash_key = _make_hash_key(args, kwargs)

            if hash_key not in cache_store:
                cache_store[hash_key] = (args, kwargs)

                if len(cache_store) > maxsize * 2:
                    to_remove = len(cache_store) - maxsize
                    for _ in range(to_remove):
                        cache_store.popitem(last=False)

            return _cached(hash_key)

        def cache_clear():
            cache_store.clear()
            return _cached.cache_clear()

        wrapper.cache_info = _cached.cache_info
        wrapper.cache_clear = cache_clear
        return wrapper

    return decorator


@njit(cache=True)
def run_raycasting_loopy(depth_image, T_cam_to_world, grid_shape, fx, fy, cx, cy, origin, step, resolution, filter_ground = False,
                         ground_plane = None):
    """
    A "C-style" version of run_raycasting that uses explicit loops instead of
    NumPy vector operations, designed for optimal Numba performance.
    Reference: https://numba.readthedocs.io/en/stable/user/performance-tips.html#loops

    `ground_plane`: (nx, ny, nz, d, clearance), the frame's floor in camera axes with n
    toward the camera, so n.p + d is a point's height over it. A hit within `clearance`
    of it, above or below, still clears its ray but is not marked occupied: below it is
    kept, for a low platform taken as the floor still has the foot of its face.
    """
    occupancy_grid = np.zeros(grid_shape)
    depth_height, depth_width = depth_image.shape

    grid_shape_x, grid_shape_y, grid_shape_z = grid_shape
    origin_x, origin_y, origin_z = origin

    cam_orig_x = T_cam_to_world[0, 3]
    cam_orig_y = T_cam_to_world[1, 3]
    cam_orig_z = T_cam_to_world[2, 3]

    start_voxel_x = int(np.floor((cam_orig_x - origin_x) / resolution))
    start_voxel_y = int(np.floor((cam_orig_y - origin_y) / resolution))
    start_voxel_z = int(np.floor((cam_orig_z - origin_z) / resolution))

    for v in range(0, depth_height, step):
        for u in range(0, depth_width, step):
            d = depth_image[v, u]
            if (not np.isfinite(d)) or d <= 0:
                continue

            # Project to camera coordinates
            px = (u - cx) * d / fx
            py = (v - cy) * d / fy
            pz = d
            is_ground = py > 0

            # Transform to world coordinates (manual matrix multiplication)
            pw_x = T_cam_to_world[0, 0] * px + T_cam_to_world[0, 1] * py + T_cam_to_world[0, 2] * pz + T_cam_to_world[0, 3]
            pw_y = T_cam_to_world[1, 0] * px + T_cam_to_world[1, 1] * py + T_cam_to_world[1, 2] * pz + T_cam_to_world[1, 3]
            pw_z = T_cam_to_world[2, 0] * px + T_cam_to_world[2, 1] * py + T_cam_to_world[2, 2] * pz + T_cam_to_world[2, 3]

            # Calculate end voxel
            end_voxel_x = int(np.floor((pw_x - origin_x) / resolution))
            end_voxel_y = int(np.floor((pw_y - origin_y) / resolution))
            end_voxel_z = int(np.floor((pw_z - origin_z) / resolution))

            # Bresenham's line algorithm (simplified)
            diff_x = end_voxel_x - start_voxel_x
            diff_y = end_voxel_y - start_voxel_y
            diff_z = end_voxel_z - start_voxel_z

            steps = max(abs(diff_x), abs(diff_y), abs(diff_z))
            if steps == 0:
                continue

            # Each voxel coordinate is monotone along the ray and the grid is a box, so a
            # ray that has left the grid never re-enters: stop there. A far point (open
            # ground, outdoors) would otherwise walk hundreds of voxels outside it.
            inside = False
            for i in range(steps + 1):
                t = i / steps
                interp_x = int(round(start_voxel_x + t * diff_x))
                interp_y = int(round(start_voxel_y + t * diff_y))
                interp_z = int(round(start_voxel_z + t * diff_z))

                if (0 <= interp_x < grid_shape_x and
                    0 <= interp_y < grid_shape_y and
                    0 <= interp_z < grid_shape_z):
                    occupancy_grid[interp_x, interp_y, interp_z] -= 0.05
                    inside = True
                elif inside:
                    break

            if (0 <= end_voxel_x < grid_shape_x and
                0 <= end_voxel_y < grid_shape_y and
                0 <= end_voxel_z < grid_shape_z):
                if filter_ground and is_ground:
                    pass
                elif ground_plane is not None and abs(ground_plane[0] * px + ground_plane[1] * py + ground_plane[2] * pz
                                                      + ground_plane[3]) < ground_plane[4]:
                    pass
                else:
                    occupancy_grid[end_voxel_x, end_voxel_y, end_voxel_z] += 0.2

    # Explicit clipping loop
    for i in range(grid_shape_x):
        for j in range(grid_shape_y):
            for k in range(grid_shape_z):
                if occupancy_grid[i, j, k] < -0.1:
                    occupancy_grid[i, j, k] = -0.1
                elif occupancy_grid[i, j, k] > 0.1:
                    occupancy_grid[i, j, k] = 0.1

    return occupancy_grid
