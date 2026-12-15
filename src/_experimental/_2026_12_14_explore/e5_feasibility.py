"""Step E5: writes <out>/feasibility.csv (one row per method and configuration) from the facts of
the methods' NOTES.md, robot_segmentation/extension/robots.py, MAPPING-Fixes.md and
RESULTS-ExtendedSegmentedImage.md (sources in the cells). Arguments: method:config=note, for the
notes of the RoboPose check (e5_export_frames.py, e5_robopose_render.py)."""
import csv, sys
OUT="/home/robert/WORK/our_papers/paper-RAS2027-ProprioTransfer/results/explore_2026_12_14/feasibility.csv"
R="RESULTS-ExtendedSegmentedImage.md table"
cfg = {
 "panda": dict(model="Menagerie franka_emika_panda (robots.py:28); the methods' own Panda URDF (DREAM panda-description)",
   joint="known: labels panda_joint1..7 (rad) = the model's joint1..7 and DREAM's names (robots.py:29)",
   intr="DREAM _camera_settings.json (fx 615.5, fy 615.2); camera fit held-out IoU 0.88 (" + R + ")",
   vis="0.04", kp_ok="yes: the released Panda keypoints (link0,2,3,4,6,7,hand)"),
 "so101-side": dict(model="Menagerie robotstudio_so101 (MJCF, robots.py:42)",
   joint="partly: labels in LeRobot units [-100,100] mapped linearly onto the model's joint ranges, with fitted per-joint offsets (calibrate=True, robots.py:42-45; up to 1.80 rad in camera.yaml); the mapping was not verified",
   intr="fitted camera camera.yaml, held-out IoU 0.54 (" + R + ")", vis="0.78",
   kp_ok="yes: a serial chain (5 arm joints + gripper); link-frame origins can be chosen as keypoints"),
 "koch-laptop": dict(model="Menagerie low_cost_robot_arm (MJCF, robots.py:46)",
   joint="fixed 2026-12-08: signs [-1,1,-1,-1,1,1], no offsets (MAPPING-Fixes.md fixes 1-2); the wrist roll sign and 0/180 deg cannot be decided from silhouettes",
   intr="fitted camera, held-out IoU 0.37 (v1 0.27); the camera probably moved between train and test episodes (MAPPING-Fixes.md)", vis="0.37",
   kp_ok="yes: a serial chain (5 arm joints + gripper)"),
 "aloha-high": dict(model="Menagerie trossen_vx300s (MJCF, robots.py:31), the left arm",
   joint="verified: start pose and arm side check out (MAPPING-Fixes.md, 'Not changed')",
   intr="fitted camera, held-out IoU 0.43 (aspect fixed 4:3); only the wrist and the gripper are in the frame (" + R + ")", vis="1.00",
   kp_ok="partly: definable on the model, but most of them are outside the frame (only wrist and gripper visible)"),
 "g1": dict(model="Menagerie unitree_g1 (MJCF), the left-arm subtree from left_shoulder_pitch_link (robots.py:37-41)",
   joint="known: label names = model joint names (7 left-arm joints, rad)",
   intr="fitted camera, held-out IoU 0.71 (" + R + ")", vis="0.00",
   kp_ok="yes: the 7-joint left arm as a chain from the shoulder; the base is the torso (floating in the model)"),
 "ur5": dict(model="Menagerie universal_robots_ur5e in place, not fitted (" + R + ")",
   joint="none: the dataset gives the gripper pose only; the inverse kinematics to joints was not built",
   intr="none (no camera fit)", vis="1.00", kp_ok="yes on the model, but no joint labels to train or test them"),
 "al5d-real": dict(model="none (no Menagerie model; a model from al5d_ee_pose.py was proposed)",
   joint="none (no model)", intr="none", vis="0.92", kp_ok="no model"),
}
methods = {
 "robopose": dict(fmt="URDF read by pybullet (BulletSceneRenderer, OneUrdfDataset); MJCF must be converted (done for so101-side and g1 by <new>/e5_export_frames.py)",
   kp="n/a: render-and-compare, no keypoints"),
 "holistic": dict(fmt="URDF read by the bundled urdfpytorch (lib/utils/urdf_robot.py:45) plus code per robot (DoF, keypoints, joint bounds; NOTES 6); MJCF must be converted",
   kp=None),
 "robopepp": dict(fmt="URDF read by pytorch_kinematics build_serial_chain_from_urdf (models/robot_arm.py:105) plus a robot class and head sizes (NOTES 6); MJCF must be converted",
   kp=None),
}
rows = []
for mname, mm in methods.items():
    for c, cc in cfg.items():
        fmt = "yes: the release's own Panda URDF" if c == "panda" else ("n/a (no model)" if c == "al5d-real" else mm["fmt"])
        if c == "al5d-real":
            block = "no robot model"
        elif c == "ur5":
            block = "no joint labels (gripper pose only)"
        elif c == "panda":
            block = "none for holistic and robopepp (pretrained, reproduced); robopose: the pretrained models cannot be downloaded" if mname == "robopose" else "none (pretrained model, reproduced)"
        else:
            block = {"robopose": "no pretrained model for this robot; training needs DREAM-format synthetic renderings, and the repository has no generator from a URDF (NOTES 7)",
                     "holistic": "no pretrained model for this robot; training needs DREAM-format synthetic renderings with keypoints, no generator in the repository",
                     "robopepp": "no pretrained model for this robot; training needs DREAM-format synthetic renderings with keypoints and boxes, no generator in the repository"}[mname]
        note = ""
        rows.append(dict(method=mname, config=c, model=cc["model"], model_format_ok=fmt, joint_mapping=cc["joint"],
                         intrinsics=cc["intr"], keypoints=mm["kp"] or cc["kp_ok"], visible=cc["vis"], blocking=block, note=note))
notes = dict(a.split("=", 1) for a in sys.argv[1:])
for r in rows:
    k = f'{r["method"]}:{r["config"]}'
    if k in notes:
        r["note"] = notes[k]
with open(OUT, "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0]))
    w.writeheader(); w.writerows(rows)
print(len(rows), "rows")
