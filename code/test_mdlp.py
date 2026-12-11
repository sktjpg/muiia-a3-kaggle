import numpy as np

from mdlp import _mdlp_cuts

STUDY_GUIDE_CUT = 7.5


def test_fourteen_value_example_gives_single_cut():
    x = np.arange(1, 15, dtype=float)
    y = np.array([0] * 7 + [1, 0] + [1] * 5)
    assert _mdlp_cuts(x, y, 2).tolist() == [STUDY_GUIDE_CUT]


if __name__ == "__main__":
    test_fourteen_value_example_gives_single_cut()
    print("MDLP 14-value example: cut at", STUDY_GUIDE_CUT, "OK")
