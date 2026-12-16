"""THE control frame offset: the data pose frame P in the left depth camera.

The policy, the SLAM data and the arm servers all speak about ONE frame, the
data pose frame P. It is not a model frame: it is `names.depth_camera_frame(side)`
(the Orbbec left eye, `<side>_dcam_left`, a site/frame of the model) composed
with a fixed offset,

    T_world_P = T_world_dcamleft @ T_dcamleft_P.

The offset is the model DEFAULT (DEFAULT_OFFSET, the same numbers on both
sides), or an optional PER-DEVICE HAND-EYE CALIBRATION FILE (JSON, format
below). This module is the ONE place that holds / reads it (issue #42 N2, D1).
The kinematics applies it (openarm_gripette_simu.kinematics ->
ArmSpec.control_offset), so the sim server, the real server and every IK / FK
on the control frame use it; nothing else may re-derive it. Plain Python, no
numpy: this package has no dependencies.

The default is a constant, not a file: a calibration file is per-device and
per-side (its "side" / "parent_frame" are checked), while the default is one
value for both sides (see DEFAULT_OFFSET). Measure each Gripette on the arm
(ChArUco) and pass its own file (grpc_server_real --camera_calib PATH; "none" =
identity, with a warning). An EXPLICIT path that is missing or invalid raises.
"""

import json
import logging
import math
from pathlib import Path

from . import names

log = logging.getLogger(__name__)

# The DEFAULT P (no file given), (t_mm, rotvec_deg) of T_dcamleft_P, the SAME on
# both sides, each in its own <side>_dcam_left (2026-12-10-dcam-depth frames): ZERO,
# P = the Orbbec IR-left optical centre itself (2026-12-12). That is the SLAM pose
# frame by construction (offline_vslam's localTransform has no translation), so it
# is also the same physical point on the mirrored left unit. The 2026-12-10 rig
# calibrations (per-device fisheye intrinsics + SLAM-vs-board hand-eye):
#   right grabette-6867809a: t (-0.72, 1.77, 5.51) mm, rotvec (-0.05, 0, -0.55) deg;
#   left  grabette-95f652dc: t (-1.04, -0.44, 3.84) mm, rotvec (-0.47, -0.07, -0.04) deg
# are hand-eye bias, not physical: the board rig calibration matches the corrected
# CAD (0.25-0.75 deg, <= 0.5 mm on both units) and silhouette fits showed no camera
# mount correction is warranted. Their mean z (4.7 mm) was the default on
# 2026-12-11 only. Replaces the right-only 2026-11-28 ChArUco hand-eye file
# (generic fisheye intrinsics, 2.3 % short in focal: t (0.451, -3.579, -8.450) mm,
# rotvec (-1.164, -0.593, -0.872) deg here; 9.2 mm / 1.57 deg from this P) and the
# left identity. Being the identity, it equals the explicit "none" except for the
# warning that one logs.
DEFAULT_OFFSET = ((0.0, 0.0, 0.0), (0.0, 0.0, 0.0))
NONE = "none"                       # explicit identity (no calibration)
# The model frames a calibration must be expressed in: the FIRST word of its
# "model" field. Since 2026-12-10 the dcam eyes sit 4.790 mm further back along
# their optical axis than in the 2026-12-03 export (D1, 2026-12-07, had moved
# them 13.240 mm), under the SAME frame names, so a file measured in older
# frames would be off by the difference. Such a file is refused, never
# reinterpreted.
MODEL_FRAMES = "2026-12-10-dcam-depth"
# Older generations this package knows -> the exact conversion of a file's
# t_mm z into MODEL_FRAMES (the eyes only moved along their own z; rotation
# unchanged): z_new = z_old + shift.
_Z_SHIFT_MM = {"2026-12-03": +4.790, "2026-12-07-dcam-depth": -8.450}
_REQUIRED = ("format", "device", "date", "method", "side", "parent_frame",
             "model", "t_mm", "rotvec_deg")


def load_calibration(path) -> dict:
    """Read and validate one hand-eye calibration file; raises ValueError."""
    path = Path(path)
    try:
        cal = json.loads(path.read_text())
    except (OSError, json.JSONDecodeError) as e:
        raise ValueError(f"hand-eye calibration {path}: cannot read ({e})") from e
    missing = [k for k in _REQUIRED if k not in cal]
    if missing:
        raise ValueError(f"hand-eye calibration {path}: missing {missing}")
    if cal["format"] != 1:
        raise ValueError(f"hand-eye calibration {path}: unsupported format {cal['format']!r}")
    model = cal["model"].split()[0] if isinstance(cal["model"], str) and cal["model"].split() else None
    if model != MODEL_FRAMES:
        msg = (f"hand-eye calibration {path}: model {cal['model']!r} is not {MODEL_FRAMES!r}, the "
               f"frames this package's dcam_left is in")
        old = model if model in _Z_SHIFT_MM else None
        if old is not None:
            # A generation this package knows: the exact conversion.
            dz = _Z_SHIFT_MM[old]
            msg += (f". A file measured in the {old} frames converts exactly: t_mm z "
                    f"{'+' if dz > 0 else '-'}= {abs(dz):.3f} (the eye moved {-dz:+.3f} mm along "
                    f"its own z; rotation unchanged), then set model to {MODEL_FRAMES!r}")
        else:
            msg += "; re-measure (or convert) it in those frames"
        raise ValueError(msg)
    side = cal["side"]
    if side not in names.SIDES or cal["parent_frame"] != names.depth_camera_frame(side):
        raise ValueError(f"hand-eye calibration {path}: parent_frame {cal['parent_frame']!r} "
                         f"is not the {side!r} depth camera frame")
    for k in ("t_mm", "rotvec_deg"):
        v = cal[k]
        if not (isinstance(v, list) and len(v) == 3
                and all(isinstance(x, (int, float)) and math.isfinite(x) for x in v)):
            raise ValueError(f"hand-eye calibration {path}: {k} must be 3 finite numbers")
    return cal


def offset_mm_deg(side: str, calib=None):
    """(t_mm, rotvec_deg) of P in `side`'s dcam_left frame.

    calib: None = DEFAULT_OFFSET (both sides); a path = that per-device file
    (must exist and be valid: a typo never silently becomes identity; its side
    must match); "none" = identity (the bare depth-corrected dcam_left), with
    one warning."""
    if side not in names.SIDES:
        raise ValueError(f"side must be one of {names.SIDES}, got {side!r}")
    if calib is None:
        return DEFAULT_OFFSET
    if str(calib) == NONE:
        log.warning("no hand-eye calibration for %s: using %s", side,
                    names.depth_camera_frame(side))
        return (0.0, 0.0, 0.0), (0.0, 0.0, 0.0)
    cal = load_calibration(calib)
    if cal["side"] != side:
        raise ValueError(f"hand-eye calibration {calib} is for side {cal['side']!r}, not {side!r}")
    return tuple(float(v) for v in cal["t_mm"]), tuple(float(v) for v in cal["rotvec_deg"])


def offset_matrix(side: str, calib=None):
    """4x4 T_dcamleft_P (metres), as nested lists (Rodrigues' formula)."""
    t_mm, rv_deg = offset_mm_deg(side, calib)
    rv = [math.radians(v) for v in rv_deg]
    th = math.sqrt(sum(v * v for v in rv))
    R = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]
    if th > 0.0:
        kx, ky, kz = (v / th for v in rv)
        K = [[0.0, -kz, ky], [kz, 0.0, -kx], [-ky, kx, 0.0]]
        K2 = [[sum(K[i][k] * K[k][j] for k in range(3)) for j in range(3)] for i in range(3)]
        s, c = math.sin(th), 1.0 - math.cos(th)
        R = [[R[i][j] + s * K[i][j] + c * K2[i][j] for j in range(3)] for i in range(3)]
    return [[*R[0], t_mm[0] * 1e-3], [*R[1], t_mm[1] * 1e-3],
            [*R[2], t_mm[2] * 1e-3], [0.0, 0.0, 0.0, 1.0]]
