"""Controller regression tests with deterministic synthetic packing outcomes."""
from pathlib import Path
import sys
import unittest
from unittest.mock import patch
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"src"))
import new_ILS_southampton as alg


def simulate(n, improve_at=None, standalone=False, restarts=1):
    events = []
    labels = ["x_0"] + [f"{axis}_{d}" for axis in "xyz" for d in (90,180,270)]
    def pack(kind):
        def call(*args, **kwargs):
            events.append(kind)
            score = 0.5 if kind == "L" and events.count("L") == improve_at else 0.1
            item = dict(array=np.ones(1), orientation="x_0", score=score)
            return [[item]*(n-1), [item]], [np.ones(1)]*2, [0,0], [list(range(n-1)),[n-1]]
        return call
    with patch.multiple(alg, packing_3D_voxel_lookback=pack("C"),
                        improved_repack=pack("L"), kick_repacking=pack("K"),
                        improve_pieces_selection_ls=lambda *a, **k: 0,
                        get_final_performance=lambda *a:(2,0.1,a[-1][0][0]["score"])):
        kw = dict(object_info_total=[{} for _ in range(n)], nfv_pool=None, ifv_pool=None,
                  max_radio=100,rho=1,orientations=None,ils_orientations=None,
                  orientations_list=labels,packing_alg="SCH",selection_type="bounding_box",
                  selection_range="bottom_top",accessible_check=True,SCH_nesting_strategy="test",
                  orien_evaluation="test",container_size=(2,2,2),container_shape="cube",
                  trial_observer=lambda:events.append("T"),kick_level="large")
        if standalone:
            alg.improved_ILS.__wrapped__(ALG="ILS",ls_limit=20,**kw)
        else:
            alg.improved_GRASP_ILS.__wrapped__(restart_limit=restarts,**kw)
    return "".join(events)


class TestTrials(unittest.TestCase):
    def test_even_and_restart_boundary(self):
        trial = "T"+"L"*9
        self.assertEqual(simulate(4,restarts=2),("C"+trial*2+"K"+trial*2)*2)

    def test_odd_threshold(self):
        trial = "T"+"L"*9
        self.assertEqual(simulate(5),"C"+trial*3+"K"+trial*2)

    def test_improvement_resets_only_failures(self):
        trial = "T"+"L"*9
        self.assertEqual(simulate(4,improve_at=11),"C"+trial+"TLL"+trial*2)

    def test_standalone(self):
        self.assertEqual(simulate(4,standalone=True),"C"+("T"+"L"*9)*2+"KTLL")


if __name__ == "__main__":
    unittest.main()
