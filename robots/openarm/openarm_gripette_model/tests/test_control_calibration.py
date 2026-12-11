"""control_frame.py: the default P (both sides) and the per-device hand-eye calibration FILE (#42 D1).
    uv run pytest robots/openarm/openarm_gripette_model/tests/test_control_calibration.py
"""
import json
import logging

import pytest
from openarm_gripette_model import control_frame as cf
from openarm_gripette_model import names

# The constant control_frame.py held before D1 (2026-12-03 models, P in the
# then r_dcam_left; the 2026-11-28 hand-eye, the default right file until the
# default P). The 2026-12-10 models moved the eyes -4.790 mm along their own z,
# so the same physical P is that constant minus the depth along z.
PRE_D1 = ((0.451, -3.579, -13.240), (-1.164, -0.593, -0.872))
DEPTH_MM = 4.790
# The 2026-12-10 rig calibrations (P in <s>_dcam_left of the 2026-12-10-dcam-depth models).
RIG_2026_12_10 = {"r": ((-0.72, 1.77, 5.51), (-0.05, 0.0, -0.55)),
                  "l": ((-1.04, -0.44, 3.84), (-0.47, -0.07, -0.04))}


@pytest.mark.parametrize("side", names.SIDES)
def test_default_is_the_same_on_both_sides_no_warning(side, caplog):
    """The default P: t (0, 0, 4.7) mm on the optical axis, no rotation, in each side's own
    dcam_left; calibrated (no identity warning)."""
    with caplog.at_level(logging.WARNING):
        assert cf.offset_mm_deg(side) == cf.DEFAULT_OFFSET == ((0.0, 0.0, 4.7), (0.0, 0.0, 0.0))
        M = cf.offset_matrix(side)
    assert caplog.text == ""
    assert M == [[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0047], [0.0, 0.0, 0.0, 1.0]]


def test_default_is_the_rig_calibrations_mean_z_residuals_below_noise():
    """Provenance of DEFAULT_OFFSET: z = the mean of the two units' (4.675 mm, rounded to 4.7);
    their residuals (<= 1.8 mm lateral, <= 0.9 mm z, <= 0.55 deg per axis) are below the
    calibration noise (lateral +-2 mm, z +-4 mm, rotation < 0.6 deg)."""
    t0 = cf.DEFAULT_OFFSET[0]
    assert t0[2] == pytest.approx(sum(t[2] for t, _ in RIG_2026_12_10.values()) / 2, abs=0.05)
    for t, rv in RIG_2026_12_10.values():
        assert max(abs(t[0] - t0[0]), abs(t[1] - t0[1])) <= 1.8
        assert abs(t[2] - t0[2]) <= 0.9
        assert max(map(abs, rv)) <= 0.55 and sum(x * x for x in rv) ** 0.5 < 0.6


def test_the_2026_11_28_right_file_in_the_new_frames():
    """The superseded right default (2026-11-28 ChArUco hand-eye, generic fisheye intrinsics)
    converts exactly into the 2026-12-10 frames (z + 4.790 mm) and is 13.6 mm / 1.57 deg from
    the default P, mostly along the optical axis (z -8.450 -> +4.700 mm)."""
    t = (PRE_D1[0][0], PRE_D1[0][1], PRE_D1[0][2] + DEPTH_MM)
    assert t[2] == pytest.approx(-8.450, abs=1e-12)
    d = [a - b for a, b in zip(cf.DEFAULT_OFFSET[0], t)]
    assert 13.6 < sum(x * x for x in d) ** 0.5 < 13.7 and d[2] == pytest.approx(13.15, abs=1e-9)
    assert 1.56 < sum(x * x for x in PRE_D1[1]) ** 0.5 < 1.58


def test_explicit_none_is_identity(caplog):
    with caplog.at_level(logging.WARNING):
        for side in names.SIDES:
            assert cf.offset_matrix(side, "none") == [[1.0, 0, 0, 0], [0, 1.0, 0, 0],
                                                      [0, 0, 1.0, 0], [0, 0, 0, 1.0]]
    assert "no hand-eye calibration for r" in caplog.text
    assert f"no hand-eye calibration for l: using {names.depth_camera_frame('l')}" in caplog.text


# A valid per-device file (the format --camera_calib takes): the right 2026-12-10 rig calibration.
VALID = {"format": 1, "device": "grabette-6867809a", "date": "2026-12-10",
         "method": "rig calibration + SLAM-vs-board hand-eye", "side": "r",
         "parent_frame": names.depth_camera_frame("r"),
         "model": "2026-12-10-dcam-depth (the 2026-12-03 export with the dcam eyes moved -4.790 mm)",
         "t_mm": list(RIG_2026_12_10["r"][0]), "rotvec_deg": list(RIG_2026_12_10["r"][1])}


def _write(tmp_path, **change):
    cal = dict(VALID)
    cal.update(change)
    for k, v in change.items():
        if v is None:
            del cal[k]
    p = tmp_path / "cal.json"
    p.write_text(json.dumps(cal))
    return p


def test_model_frames_are_checked(tmp_path):
    """A file that names the depth-corrected frames (first word of model) is accepted
    whatever its free-text tail, and overrides the default."""
    want = RIG_2026_12_10["r"]
    assert cf.offset_mm_deg("r", _write(tmp_path)) == want
    assert cf.offset_mm_deg("r", _write(tmp_path, model=cf.MODEL_FRAMES)) == want


def test_conversion_advice_only_for_a_known_older_file(tmp_path):
    """F1 fix 1 (m-4): the exact z conversion is given only for the generations
    the package knows: 2026-12-03 (z += 4.790) and 2026-12-07-dcam-depth (D1,
    z -= 8.450)."""
    with pytest.raises(ValueError, match=r"t_mm z \+= 4\.790"):
        cf.offset_matrix("r", _write(tmp_path, model="2026-12-03 export"))
    with pytest.raises(ValueError, match=r"t_mm z -= 8\.450"):
        cf.offset_matrix("r", _write(tmp_path, model="2026-12-07-dcam-depth (D1)"))
    for other in ("2027-01-01-next", "typo", "2026-12-07-dcam-depth-v2"):
        with pytest.raises(ValueError, match="re-measure") as e:
            cf.offset_matrix("r", _write(tmp_path, model=other))
        assert "t_mm z" not in str(e.value)


def test_override_path_is_used(tmp_path):
    p = _write(tmp_path, t_mm=[1.0, 2.0, 3.0], rotvec_deg=[0.0, 0.0, 90.0])
    M = cf.offset_matrix("r", p)
    assert [M[i][3] for i in range(3)] == [0.001, 0.002, 0.003]
    assert M[0][1] == pytest.approx(-1.0) and M[1][0] == pytest.approx(1.0)


@pytest.mark.parametrize("change,msg", [
    ({"t_mm": None}, "missing"),
    ({"t_mm": [1.0, 2.0]}, "3 finite"),
    ({"rotvec_deg": [0.0, "x", 0.0]}, "3 finite"),
    ({"format": 2}, "format"),
    ({"parent_frame": names.camera_frame("r")}, "parent_frame"),
    ({"side": "l"}, "parent_frame"),
    ({"model": None}, "missing"),
    ({"model": ""}, "model"),
    ({"model": 7}, "model"),
    # D1 review I1: a file measured in older frames would count the depth wrongly.
    ({"model": "2026-12-03", "t_mm": list(PRE_D1[0])}, r"t_mm z \+= 4\.790"),
    ({"model": "2026-12-07-dcam-depth"}, r"t_mm z -= 8\.450"),
    ({"model": "2026-12-10-dcam-depth-v2"}, "model"),
])
def test_invalid_file_fails_loudly(tmp_path, change, msg):
    with pytest.raises(ValueError, match=msg):
        cf.offset_matrix("r", _write(tmp_path, **change))


def test_missing_or_garbled_file_or_wrong_side_fails(tmp_path):
    with pytest.raises(ValueError, match="cannot read"):
        cf.offset_matrix("r", tmp_path / "nope.json")
    (tmp_path / "bad.json").write_text("{")
    with pytest.raises(ValueError, match="cannot read"):
        cf.offset_matrix("r", tmp_path / "bad.json")
    with pytest.raises(ValueError, match="not 'l'"):
        cf.offset_matrix("l", _write(tmp_path))
