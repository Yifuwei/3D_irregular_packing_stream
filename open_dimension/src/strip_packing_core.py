"""Constructive strip packing with explicit orientation and feasibility checks."""
import copy
import numpy as np
from SCH_iter_ls import SC_heuristic
from function_lib import insert_add


class PackingError(RuntimeError):
    """All requested orientations failed for a piece; no partial result is valid."""


def packing_height(array):
    occupied_z = np.flatnonzero(np.any(array != 0, axis=(0, 1)))
    return int(occupied_z[-1] + 1) if occupied_z.size else 0


def oriented_candidates(info, orientations):
    """Launcher's identity + single-axis quarter turns (10 transforms, not 24)."""
    for degree in orientations[0]:
        if int(degree) % 90:
            raise ValueError('Only multiples of 90 degrees are supported')
        for axis in (['x'] if degree == 0 else orientations[1]):
            if axis not in ('x', 'y', 'z'):
                raise ValueError('Unknown rotation axis: ' + str(axis))
            item = copy.deepcopy(info)
            plane = {'x': (1, 2), 'y': (0, 2), 'z': (0, 1)}[axis]
            array = np.rot90(info['array'], int(degree) // 90, axes=plane)
            coords = np.nonzero(array)
            if not coords[0].size:
                raise ValueError('Cannot pack an empty piece')
            item['array'] = np.ascontiguousarray(array[tuple(slice(int(c.min()), int(c.max()) + 1) for c in coords)], dtype=np.uint8)
            item['orientation'] = f'{axis}_{int(degree)}'
            item['translation'] = (0, 0, 0)
            # Preserve the original AABB: existing IFV code rotates this metadata.
            yield item, int(degree), axis


def construct(object_info_total, nfv_pool, ifv_pool, orientations, container_size,
              container_shape, packing_alg, evaluation, nesting_strategy,
              density, axis, selection_type, accessibility, encourage_dbl,
              selection_range, random_ca, random_threshold, flag_nfv_pool,
              trace, evaluator):
    if container_shape != 'cube':
        raise ValueError('Open-dimension constructive packing supports rectangular bases only')
    if packing_alg != 'SCH':
        raise ValueError('Unsupported packing algorithm: ' + str(packing_alg))
    dimensions = tuple(int(n) for n in container_size)
    if len(dimensions) != 3 or min(dimensions) <= 0:
        raise ValueError('Container dimensions must be positive')
    scene = np.zeros(dimensions, dtype=np.int32)
    layout, order = [], []
    diagnostics = {'orientations_tried': 0, 'orientations_skipped_bounds': 0,
                   'orientations_without_position': 0}
    current_height = 0
    for index, original in enumerate(object_info_total):
        candidates = []
        for info, degree, rotate_axis in oriented_candidates(original, orientations):
            diagnostics['orientations_tried'] += 1
            extent = info['array'].shape
            if any(extent[k] > dimensions[k] for k in range(3)):
                diagnostics['orientations_skipped_bounds'] += 1
                continue
            if not layout:
                position = (0, 0, 0)
            else:
                search_height = min(current_height + extent[2], dimensions[2])
                if accessibility and search_height != current_height + extent[2]:
                    raise RuntimeError('Accessibility search needs headroom above the complete existing layout')
                position = SC_heuristic(nfv_pool, ifv_pool, info, layout, scene[:, :, :search_height],
                    search_height, dimensions, nesting_strategy, density, axis,
                    container_shape, selection_type, accessibility, encourage_dbl,
                    selection_range, flag_nfv_pool, trace)
            if not isinstance(position, tuple):
                diagnostics['orientations_without_position'] += 1
                continue
            position = tuple(int(v) for v in position)
            if any(position[k] < 0 or position[k] + extent[k] > dimensions[k] for k in range(3)):
                raise RuntimeError('Candidate position would truncate a piece')
            region = scene[tuple(slice(position[k], position[k] + extent[k]) for k in range(3))]
            if np.any((region != 0) & (info['array'] != 0)):
                raise RuntimeError('Feasibility search returned an overlapping position')
            if evaluation == 'height_only':
                score = max(current_height, position[2] + extent[2])
            else:
                trial = scene.copy()
                insert_add(trial, info['array'], position)
                score = evaluator(trial, layout, info, position, dimensions, evaluation)
                if score is None:
                    raise ValueError('Unknown orientation evaluation: ' + str(evaluation))
            candidates.append((score, position, degree, rotate_axis, info))
        if not candidates:
            raise PackingError(f'Piece {index} (type {original.get("piece_type")}) has no feasible position in any requested orientation. Base={dimensions[:2]}, height cap={dimensions[2]}.')
        # Deterministic position/orientation order breaks equal-height ties.
        candidates.sort(key=lambda candidate: (candidate[0], candidate[1][2], candidate[1][0], candidate[1][1], candidate[2], candidate[3]))
        chosen = np.random.randint(min(int(random_threshold), len(candidates))) if random_ca else 0
        _, position, _, _, packed = candidates[chosen]
        packed['translation'] = position
        insert_add(scene, packed['array'], position)
        current_height = max(current_height, position[2] + packed['array'].shape[2])
        layout.append(packed)
        order.append(index)
    construct.last_diagnostics = diagnostics
    return layout, scene, order
