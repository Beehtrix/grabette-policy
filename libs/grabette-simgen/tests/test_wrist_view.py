"""Task 11d: the wrist camera never sees the inside of the Grabette model.

Method (CPU, exact geometry): from the camera origin, cast the KB8 rays of a pixel grid
(the full-frame fisheye's rays, `rig.Rig.camera`) with mj_multiRay over the geom groups the
render draws (0-2), on the generated scene as rendered (`build_scene` -> edit_spec, `make_sim` ->
near plane). A camera pose is bad if
  (a) a ray's first gripper hit is a BACK face: the camera is inside a solid, or sees an open
      shell from inside;
  (b) a ray's first gripper hit is closer than the near clipping plane along that ray
      (WRIST_NEAR_M / the ray's component on its cube face's axis, fisheye.FACES): the plane
      would cut the surface open and show what is behind / inside it (the pre-11d navy patch);
  (c) the straight path from the nominal camera origin to the jittered one crosses a drawn
      gripper surface: the camera went through a wall;
  (d) more than MAX_NEW_SHARE of the rays see gripper surface that is hidden (occluded) from
      the nominal camera origin. Inside the housing cavity the camera sees the cavity's walls
      from the front, which (a) cannot tell from outside, and it can get there without crossing
      a drawn wall (c), through the lens opening of its own (hidden) module: seed 0 of pilot_v7.
Checked at the nominal camera and the corners of the task's jitter box (+-camera_jitter_m per
axis x +-camera_rot_jitter_deg per axis around the CAD camera: the fitted unit mounts are no
longer drawn, 2026-12-13), fingers open and closed, with the rays of the nominal intrinsics
and of every render intrinsics jitter extreme (cx, cy +-camera_pp_jitter_px, focal x
1 +- camera_focal_jitter_frac: randomize.jitter_intrinsics); and at each the gripper stays in
view (e): its share of the rays at least MIN_GRIP_SHARE_FRAC of the nominal view's.
"""
import itertools
from pathlib import Path

import mujoco
import numpy as np
import pytest

import grabette_simgen
from grabette_simgen import names  # noqa: E402
from grabette_simgen.embodiments import get_embodiment
from grabette_simgen.embodiments.floating import CAMERA_MODULE_MESH, WRIST_NEAR_M
from grabette_simgen.frames import WRIST_CAMERA, apply_cam0_mount
from grabette_simgen.randomize import sample_randomization
from grabette_simgen.sampling import SceneSample
from grabette_simgen.scene import build_scene
from grabette_simgen.spec import load_task

RED_CUBE = Path(grabette_simgen.__file__).parent / "tasks" / "red_cube_green_tray"
DRAWN = np.array([1, 1, 1, 0, 0, 0], np.uint8)     # geom groups the wrist render draws (mjvOption default)
STEP_PX = 8                                         # ray grid step at 960x720 (10800 rays)
OLD_JITTER_M, OLD_NEAR_M = 0.01, 0.020747           # pre-11d: task.yaml and znear 0.01 x extent 2.07 m
HIDDEN_TOL_M = 0.001        # (d): an occluder this close to the seen point is the same surface
# (d): share of the grid's rays that may see surface hidden from the nominal origin. A few mm of
# offset uncovers slivers beside silhouettes (the housing is 12 mm from the lens): up to ~1 % at
# +-2 mm (task-11d report); behind a wall most of the view is hidden surface (seed 0: 57 %).
MAX_NEW_SHARE = 0.02
# (e): the gripper's share of the rays at a jittered camera / intrinsics, at least this fraction of
# its share at the nominal camera with the nominal intrinsics (same finger q). Measured 2026-12-13
# (scene below; nominal 852 / 1350 of 10800 rays open / closed): min 0.59 / 0.64 over the 9 x 65
# cases (cx, cy +20 px: the image centre moves away from the gripper), 0.73 / 0.79 with the
# previous +-1 deg and nominal intrinsics
MIN_GRIP_SHARE_FRAC = 0.5


def _rays(kb8) -> tuple[np.ndarray, np.ndarray]:
    """The grid's unit rays (optical frame) of the KB8 camera at 960x720, and each ray's component
    on the axis of the cube face that renders it (front +z, sides +-x, +-y)."""
    u, v = np.meshgrid(np.arange(STEP_PX / 2, 960, STEP_PX), np.arange(STEP_PX / 2, 720, STEP_PX))
    rays = kb8.rays(np.c_[u.ravel(), v.ravel()])
    return rays, np.max(np.c_[rays[:, 2], np.abs(rays[:, 0]), np.abs(rays[:, 1])], axis=1)


def _intrinsics_extremes(rig, cfg) -> dict:
    """{label: (rays, face)} at every render intrinsics jitter extreme of the task's cfg."""
    import dataclasses

    from grabette_simgen.randomize import RandomizationSample, jitter_intrinsics
    p, f = cfg.camera_pp_jitter_px, cfg.camera_focal_jitter_frac
    out = {}
    for dx, dy, s in itertools.product((-p, p), (-p, p), (1 - f, 1 + f)):
        r = RandomizationSample(1.0, np.zeros(3), None, None, camera_pp_shift_px=np.array([dx, dy]),
                                camera_focal_scale=s)
        kb8 = dataclasses.replace(rig, intrinsics=jitter_intrinsics(rig.intrinsics, r)).camera(960, 720)
        out[f"pp({dx:+g},{dy:+g}) f{s:g}"] = _rays(kb8)
    return out


def _setup() -> dict:
    spec = load_task(RED_CUBE)
    emb = get_embodiment("floating")
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = np.diag([1.0, -1.0, -1.0]), [0.1, 0.0, 0.2]   # gripper down, 20 cm up
    scene = SceneSample(poses={"cube": (0.2, 0.0, 0.0), "tray": (0.2, 0.3, 0.0)}, start_T_L=T, table_h0=0.2)
    model, idx = build_scene(spec, emb, scene, None)
    sim = emb.make_sim(model)                       # sets the near plane
    emb.reset(sim, scene)
    kb8 = emb.rig.camera(960, 720)
    rays, face = _rays(kb8)
    return dict(spec=spec, emb=emb, model=sim.model, data=sim.data, idx=idx, rays=rays, face=face, kb8=kb8,
                sim=sim, extremes=_intrinsics_extremes(emb.rig, spec.environment.randomize))


@pytest.fixture(scope="module")
def setup():
    return _setup()


def _view_problems(s, offset, rot, near, q=(0.0, 0.0), rays=None, min_grip=0, counts=None) -> list[str]:
    """(a) / (b) / (c) / (d) of the module doc for one camera pose: offset (m, camera body frame,
    as randomize adds it to cam_pos), rot (rotvec deg, optical frame: the jitter), finger q;
    rays: (rays, face) of a jittered-intrinsics camera (`_rays`), None = the nominal ones;
    (e) fewer than `min_grip` rays see the gripper; `counts` (a list) gets that ray count."""
    rays, face = (s["rays"], s["face"]) if rays is None else rays
    m, d = s["model"], s["data"]
    cam = m.camera(WRIST_CAMERA).id
    pos0, quat0 = m.cam_pos[cam].copy(), m.cam_quat[cam].copy()
    qadr = [m.joint(j).qposadr[0] for j in (names.PROXIMAL, names.DISTAL)]
    q0 = d.qpos[qadr].copy()
    try:
        d.qpos[qadr] = q
        mujoco.mj_forward(m, d)
        p_nom = d.cam_xpos[cam].copy()
        m.cam_pos[cam] = pos0 + np.asarray(offset)
        apply_cam0_mount(m, rot)
        mujoco.mj_forward(m, d)
        p = d.cam_xpos[cam].copy()
        R = d.cam_xmat[cam].reshape(3, 3) @ np.diag([1.0, -1.0, -1.0])     # optical axes in the world
        vec = rays @ R.T
        n = len(vec)
        gid, dist, nrm = np.zeros(n, np.int32), np.zeros(n), np.zeros(3 * n)
        mujoco.mj_multiRay(m, d, p, np.ascontiguousarray(vec).ravel(), DRAWN, 1, -1, gid, dist, nrm, n, 10.0)
        grip = (gid >= 0) & np.isin(m.geom_bodyid[np.maximum(gid, 0)], s["idx"].gripper_bodies)
        out = []
        if counts is not None:
            counts.append(int(grip.sum()))
        if grip.sum() < min_grip:
            out.append(f"(e) only {grip.sum()} rays see the gripper (< {min_grip})")
        back = grip & (np.einsum("ij,ij->i", nrm.reshape(n, 3), vec) > 0)
        if back.any():
            out.append(f"(a) {back.sum()} rays see a back face")
        cut = grip & (dist < near / face)
        if cut.any():
            out.append(f"(b) {cut.sum()} rays hit the gripper inside the near plane (min {dist[cut].min() * 1e3:.1f} mm)")
        step = p - p_nom
        if np.linalg.norm(step) > 0:
            g = np.zeros(1, np.int32)
            x = mujoco.mj_ray(m, d, p_nom, step / np.linalg.norm(step), DRAWN, 1, -1, g, None)
            if 0 <= x < np.linalg.norm(step) and m.geom_bodyid[g[0]] in s["idx"].gripper_bodies:
                out.append(f"(c) the camera crossed a gripper surface {x * 1e3:.1f} mm from nominal")
            # (d) the gripper points it sees are not hidden from the nominal origin
            P = p + vec[grip] * dist[grip, None]
            to = P - p_nom
            L = np.linalg.norm(to, axis=1)
            to /= L[:, None]
            k = len(to)
            g2, d2 = np.zeros(k, np.int32), np.zeros(k)
            mujoco.mj_multiRay(m, d, p_nom, np.ascontiguousarray(to).ravel(), DRAWN, 1, -1, g2, d2, None, k, 10.0)
            hidden = (d2 >= 0) & (d2 < L - HIDDEN_TOL_M)
            if hidden.sum() > MAX_NEW_SHARE * n:
                out.append(f"(d) {hidden.sum()} rays see gripper surface hidden from the nominal camera")
        return out
    finally:
        m.cam_pos[cam], m.cam_quat[cam] = pos0, quat0
        d.qpos[qadr] = q0
        mujoco.mj_forward(m, d)


def _cases(s, jitter_m, rot_deg):
    """Nominal, and every jitter-box corner around the CAD camera (the fitted unit mounts are no
    longer drawn by the randomization, 2026-12-13)."""
    yield np.zeros(3), np.zeros(3)
    for sp, sr in itertools.product(itertools.product((-1, 1), repeat=3), repeat=2):
        yield jitter_m * np.array(sp), rot_deg * np.array(sr)


@pytest.mark.parametrize("q", [(0.0, 0.0), (-1.5707, 1.5707)], ids=["open", "closed"])
def test_camera_never_sees_inside_the_gripper(setup, q):
    s = setup
    cfg = s["spec"].environment.randomize
    m = s["model"]
    assert m.vis.map.znear * m.stat.extent == pytest.approx(WRIST_NEAR_M)          # make_sim's near plane
    module = [g for g in range(m.ngeom) if m.geom_dataid[g] >= 0 and m.mesh(m.geom_dataid[g]).name == CAMERA_MODULE_MESH]
    assert len(module) == 1 and not DRAWN[m.geom_group[module[0]]]                  # own module hidden
    counts = []
    assert not _view_problems(s, np.zeros(3), np.zeros(3), WRIST_NEAR_M, q, counts=counts)
    min_grip = MIN_GRIP_SHARE_FRAC * counts[0]           # (e): the nominal view's gripper rays
    assert counts[0] > 0.05 * len(s["rays"])              # the gripper is well in the nominal view
    bad = {}
    n = 0
    for label, rays in [("nominal", None), *s["extremes"].items()]:
        for off, rot in _cases(s, cfg.camera_jitter_m, cfg.camera_rot_jitter_deg):
            n += 1
            p = _view_problems(s, off, rot, WRIST_NEAR_M, q, rays, min_grip)
            if p:
                bad[(label, tuple(np.round(off * 1e3, 1)), tuple(np.round(rot, 2)))] = p
    assert n == 9 * (1 + 64)
    assert not bad, bad


def test_old_setting_is_caught(setup):
    """The check catches the pre-11d defects: the 20.7 mm near plane at the nominal mount (the
    navy patch of every episode), and the +-1 cm position jitter (seed 0 of pilot_v7)."""
    s = setup
    assert any(p.startswith("(b)") for p in _view_problems(s, np.zeros(3), np.zeros(3), OLD_NEAR_M))
    cfg = s["spec"].environment.randomize
    bad = [off for off, rot in _cases(s, OLD_JITTER_M, cfg.camera_rot_jitter_deg)
           if _view_problems(s, off, rot, WRIST_NEAR_M)]
    assert bad
    # pilot_v7 / v8 seed 0's drawn camera (task-11d report): offset and mount + rotation jitter
    assert _view_problems(s, [0.006317, -0.009945, 0.007148], [-4.357, 0.385, -1.779], WRIST_NEAR_M)


def test_camera_jitter_range():
    """The task's position jitter is +-2 mm per axis (user ruling 2026-11-30), uniform, and the
    rotation at most 1.5 deg per axis around the CAD camera (2026-12-13: no unit mount)."""
    spec = load_task(RED_CUBE)
    cfg = spec.environment.randomize
    assert cfg.camera_jitter_m == 0.002 and cfg.camera_rot_jitter_deg == 1.5
    scene = SceneSample(poses={"cube": (0.2, 0.0, 0.0), "tray": (0.2, 0.3, 0.4)}, start_T_L=np.eye(4), table_h0=0.2)
    spec = spec.model_copy(update={"environment": spec.environment.model_copy(update={"randomize": cfg.model_copy(
        update={"textures": cfg.textures.model_copy(update={"table": "procedural", "floor": "procedural"})})})})
    J, R = [], []
    for seed in range(200):
        r = sample_randomization(spec.environment.randomize, scene, spec, np.random.default_rng(seed))
        J.append(r.camera_jitter)
        R.append(r.camera_rot_deg)
    J, R = np.array(J), np.array(R)
    assert np.abs(J).max() <= 0.002 and np.abs(J).max() > 0.0019           # the whole box is used
    assert np.abs(J.mean(0)).max() < 0.0003 and np.all(J.std(0) > 0.001)   # centred, uniform-like (2/sqrt(3) mm)
    assert np.abs(R).max() <= 1.5 and np.abs(R).max() > 1.45
    assert np.abs(R.mean(0)).max() < 0.25                                   # centred on the CAD camera


def test_make_sim_renders_with_the_episode_intrinsics():
    """make_sim(intrinsics=jitter_intrinsics(...)) renders the full-frame fisheye through the
    episode's jittered camera (its layout), at an extreme draw (cx +20, cy -20 px, focal -1.5 %,
    rotation 1.5 deg, offset 2 mm per axis); the rig's own intrinsics stay nominal; zero jitter
    renders exactly as make_sim without intrinsics."""
    import dataclasses

    from grabette_simgen.embodiments.floating import IMG_SIZE
    from grabette_simgen.fisheye import layout
    from grabette_simgen.grounding import load_grounding
    from grabette_simgen.randomize import jitter_intrinsics
    from grabette_simgen.sampling import sample_scene

    spec = load_task(RED_CUBE)
    g = load_grounding(RED_CUBE, spec, pool=False)
    emb = get_embodiment("floating", rig=g.rig)
    nominal = dict(emb.rig.intrinsics)
    rng = np.random.default_rng(0)
    scene = sample_scene(spec, g, rng)
    rand0 = sample_randomization(spec.environment.randomize, scene, spec, rng, g.realism)
    rand = dataclasses.replace(rand0, camera_pp_shift_px=np.array([20.0, -20.0]), camera_focal_scale=0.985,
                               camera_rot_deg=np.array([1.5, -1.5, 1.5]), camera_jitter=np.array([0.002, -0.002, 0.002]))
    rand_z = dataclasses.replace(rand, camera_pp_shift_px=np.zeros(2), camera_focal_scale=1.0)
    # name: (randomization, intrinsics passed to make_sim; None = the argument left out)
    cases = {"jit": (rand, jitter_intrinsics(emb.rig.intrinsics, rand)),
             "zero": (rand_z, jitter_intrinsics(emb.rig.intrinsics, rand_z)),
             "ref": (rand_z, None)}
    imgs = {}
    for name, (r, intr) in cases.items():
        model, _ = build_scene(spec, emb, scene, r)
        sim = emb.make_sim(model, look=r.look) if intr is None else emb.make_sim(model, look=r.look, intrinsics=intr)
        emb.reset(sim, scene)
        imgs[name] = sim.render_camera()
        cam = dataclasses.replace(emb.rig, intrinsics=nominal if intr is None else intr).camera(*IMG_SIZE)
        np.testing.assert_array_equal(sim.full_frame.lay.map_x, layout(cam, *IMG_SIZE).map_x)
        sim.full_frame.close()
    assert cases["zero"][1] is emb.rig.intrinsics
    assert emb.rig.intrinsics == nominal
    np.testing.assert_array_equal(imgs["zero"], imgs["ref"])       # zero jitter: bit-identical render
    assert np.abs(imgs["jit"].astype(int) - imgs["ref"]).mean() > 5  # the jitter moves the image
    assert imgs["jit"].mean() > 20
