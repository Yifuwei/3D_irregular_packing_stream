"""Run with python test_nfv_pool.py in a CUDA-enabled packing environment."""
import importlib.util
from pathlib import Path
import sys
import unittest
from unittest.mock import patch
from collections import Counter
from itertools import product

import numpy as np


def load(folder):
    src = Path(__file__).resolve().parent / folder / "src"
    spec = importlib.util.spec_from_file_location(folder + "_lib", src / "function_lib.py")
    module = importlib.util.module_from_spec(spec)
    sys.path.insert(0, str(src))
    try:
        spec.loader.exec_module(module)
    finally:
        sys.path.pop(0)
    return module


BIN, STRIP = map(load, ("bin_packing", "open_dimension"))
A = np.zeros((2, 3, 4), np.uint8)
A[0, 0, 0] = A[1, 2, 3] = A[1, 0, 2] = 1
B = np.zeros((3, 2, 2), np.uint8)
B[0, 1, 0] = B[2, 0, 1] = B[1, 1, 1] = 1


def piece(base, axis="x", turns=0, pos=(0, 0, 0)):
    plane = {"x": (1, 2), "y": (0, 2), "z": (0, 1)}[axis]
    return dict(array=np.rot90(base, turns, plane).copy(), translation=pos,
                orientation=f"{axis}_{90 * (turns % 4)}", aabb=base.shape,
                piece_type=id(base))


def brute(layout, moving, shape):
    output = np.zeros(shape, bool)
    for item in layout:
        for a in np.argwhere(item["array"]):
            for b in np.argwhere(moving["array"]):
                p = a + item["translation"] - b
                if (p >= 0).all() and (p < shape).all():
                    output[tuple(p)] = True
    return output


class PoolTest(unittest.TestCase):
    def test_merged_wall_collisions(self):
        # The first moving voxel has y=1, but another voxel touches y=0.
        # A collision at the last y index must survive until after dilation.
        shape = (10, 10, 10)
        layout = [piece(A, pos=(5, 7, 4))]
        fixed = np.zeros(shape, np.uint8)
        fixed[5:7, 7:, 4:8] = A
        moving = piece(B)
        expected = brute(layout, moving, shape)
        self.assertTrue(expected[:, -1, :].any())
        gpu = BIN.get_nfv_gpu

        def checked(*args):
            mask = gpu(*args)
            np.testing.assert_array_equal(mask, expected)
            return mask

        with patch.object(BIN, "get_nfv_gpu", side_effect=checked) as call:
            BIN.get_feasible_boundary_rigorous_acces(
                fixed, layout, moving, shape, "cube", BIN.NFV_POOL(), BIN.IFV_POOL(), False)
            call.assert_called_once()

    def test_24_by_24(self):
        options, labels = BIN.orientation_options()
        ca = ["x_0"] + [f"{axis}_{d}" for d in options[0] if d
                        for axis in BIN.axes_for_degree(options, d)]
        self.assertCountEqual(ca, labels)
        self.assertEqual(len({BIN.NFV_POOL._rotation(label).tobytes() for label in labels}), 24)

        def oriented(base, label):
            axis, degree = label.split("_")
            array = BIN.rotate_voxel(base, int(degree), axis)
            self.assertEqual(array.shape, BIN.aabb_rotate(base.shape, label))
            return dict(piece(base), orientation=label, array=array)

        pool = BIN.NFV_POOL()
        for u, v in product(labels, repeat=2):
            a, b = oriented(A, u), oriented(B, v)
            a["translation"] = np.array(b["array"].shape) - 1
            expected = brute([a], b, tuple(np.add(a["array"].shape, a["translation"])))
            np.testing.assert_array_equal(pool.retrieve_nfv(a, b), expected)
            np.testing.assert_array_equal(pool.pre_get_nfv_gpu(a, b), expected)
        self.assertEqual((pool.all_nfv_cal, pool.val_nfv_cal, pool.rep_nfv_cal), (576, 24, 552))

    def test_relative_rotations(self):
        poses = [("x", 0)] + list(product("xyz", (1, 2, 3)))
        # Track labelled basis points through numpy's own voxel rotation.
        grid = np.indices((3, 3, 3)).transpose(1, 2, 3, 0) - 1
        matrices = {}
        for pose in poses:
            rotated = piece(grid, *pose)["array"]
            matrices[pose] = np.array([rotated[2, 1, 1], rotated[1, 2, 1],
                                       rotated[1, 1, 2]])
        counts = Counter()
        for u, v in product(poses, repeat=2):
            relative = matrices[u].T @ matrices[v]
            self.assertEqual(round(np.linalg.det(relative)), 1)
            counts[tuple(relative.flat)] += 1
        self.assertEqual(Counter(counts.values()), {10: 1, 6: 3, 4: 12, 3: 8})

        for lib in (BIN, STRIP):
            pool = lib.NFV_POOL()
            for u, v in product(poses, repeat=2):
                a, b = piece(A, *u), piece(B, *v)
                for fixed, moving in ((a, b), (b, a)):
                    fixed["translation"] = np.array(moving["array"].shape) - 1
                    shape = tuple(np.add(fixed["array"].shape, fixed["translation"]))
                    expected = brute([fixed], moving, shape)
                    direct = pool.pre_get_nfv_gpu(fixed, moving)
                    np.testing.assert_array_equal(direct, expected)
                    np.testing.assert_array_equal(pool.retrieve_nfv(fixed, moving), expected)
            self.assertEqual(len(pool.nfv_pool), 24)
            self.assertEqual((pool.val_nfv_cal, pool.rep_nfv_cal), (24, 176))

    def test_random_padded_layouts(self):
        rng = np.random.default_rng(42)
        for lib in (BIN, STRIP):
            for _ in range(20):
                a, b = [rng.integers(0, 2, size=tuple(rng.integers(1, 6, 3)),
                                     dtype=np.uint8) for _ in range(2)]
                for base in (a, b):
                    base.flat[0] = base.flat[-1] = 1
                pool = lib.NFV_POOL(max_size=1)
                for x, y in ((a, b), (b, a)):
                    item = piece(x, pos=rng.integers(0, 6, 3))
                    expected = brute([item], piece(y), (8, 8, 8))
                    item["array"] = np.pad(x, [(int(p), 2) for p in item["translation"]])
                    actual = pool.layout_nfv([item], piece(y), expected.shape)
                    np.testing.assert_array_equal(actual, expected)
                self.assertEqual(pool.rep_nfv_cal, 1)
                pool.retrieve_nfv(piece(a), piece(a))
                self.assertEqual(len(pool.nfv_pool), 1)
                self.assertEqual(pool.val_nfv_cal, 2)

    def test_transforms(self):
        for lib in (BIN, STRIP):
            for axis in "xyz":
                pool = lib.NFV_POOL()
                for k in range(4):
                    for a, b in ((piece(A, axis, k), piece(B, axis, k+1)),
                                 (piece(B, axis, k+1), piece(A, axis, k))):
                        a["translation"] = np.array(b["array"].shape) - 1
                        shape = tuple(np.add(a["array"].shape, a["translation"]))
                        np.testing.assert_array_equal(pool.retrieve_nfv(a, b), brute([a], b, shape))
                self.assertEqual((pool.val_nfv_cal, pool.rep_nfv_cal), (1, 7))

    def test_layout(self):
        for lib in (BIN, STRIP):
            pool = lib.NFV_POOL()
            layout = [piece(A), piece(A, pos=(5, 4, 3))]
            for b in (piece(B), piece(B, "z", 1)):
                shape = (7, 7, 7)
                np.testing.assert_array_equal(pool.layout_nfv(layout, b, shape), brute(layout, b, shape))
            self.assertEqual(pool.rep_nfv_cal, 2)

    def test_large_coordinate(self):
        for lib in (BIN, STRIP):
            a = piece(np.ones((1, 1, 1), np.uint8))
            b = piece(np.ones((130, 1, 1), np.uint8))
            self.assertTrue(lib.NFV_POOL().retrieve_nfv(a, b).all())

    def test_switch(self):
        shape = (10, 10, 10)
        fixed = np.zeros(shape, np.uint8)
        fixed[:2, :3, :4] = A
        for lib, func, extra in (
                (BIN, BIN.get_feasible_boundary_rigorous_acces, ()),
                (BIN, BIN.get_feasible_boundary, (False,)),
                (STRIP, STRIP.get_feasible_boundary, (False,))):
            pool = lib.NFV_POOL()
            args = [fixed, [piece(A)], piece(B), shape, "cube", pool, lib.IFV_POOL()]
            if lib is STRIP:
                args.append(shape[2])
            direct = func(*args, False, *extra)
            self.assertEqual(pool.all_nfv_cal, 0)
            cached = func(*args, True, *extra)
            self.assertEqual(pool.all_nfv_cal, 1)
            self.assertTrue(np.any(direct))
            np.testing.assert_array_equal(cached, direct)


if __name__ == "__main__":
    unittest.main()
