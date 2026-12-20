"""import_oxe04.py (PLAN-Norris-2026-12-18-Weekend, section 4.6, tier B6): xarm7-utokyo, a second lab for the xArm 7,
from the OXE dataset utokyo_xarm_pick_and_place (RLDS 0.1.0), with the RLDS importer of Norris 03 (rlds_import.py:
every n-th episode for about 5,000 frames, frames at rest dropped, 256x256, video, the level run).

The source entry is the one of the OXE survey of 2026-12-17 (results/runs/openx-survey-2026-12-17): the front camera
`image` (224x224), the joints `joint_state[0:7]` (labels.csv: joints(7), from the documentation), 10 Hz; no
end-effector level (L1 only, as xarm7-ucsd).

usage: python import_oxe04.py <import | register> xarm7-utokyo"""
import pathlib
import sys

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "_2026_12_17_norris_03"))
import rlds_import  # noqa: E402

SOURCES = {"xarm7-utokyo": dict(dataset="utokyo_xarm_pick_and_place_converted_externally_to_rlds", camera="image",
                                hz=10, joints=("joint_state", 0, 7), ee=None, robot="xArm 7",
                                pack="oxe-utokyo-xarm-pick-place", run="xarm7_utokyo")}
FIELDS = {"xarm7-utokyo": {"robot": "UFactory xArm 7", "kinematics": "YPRPRPR", "lab": "UTokyo PickPlace (OXE)",
                           "sim_real": "real", "source_resolution": "224x224",
                           "provenance": "OXE utokyo_xarm_pick_and_place_converted_externally_to_rlds 0.1.0 (RLDS), "
                                         "camera image, joint_state[0:7] (import_oxe04.py with rlds_import.py); "
                                         "pack yaml ProprioTransfer/oxe-utokyo-xarm-pick-place"}}


def import_config(config):
    rlds_import.SOURCES.update(SOURCES)
    assert not (rlds_import.DEMOPACKS / SOURCES[config]["pack"]).exists(), "the pack exists: not made again"
    return rlds_import.import_pack(config)


def register_config(config):
    import register
    src = SOURCES[config]
    return register.register_new(config, "E4", src["pack"], "image", {"L1": ["robot_levels", f"{src['run']}_L1"]},
                                 FIELDS[config], notes=f"imported, {config} (B6)")


if __name__ == "__main__":
    print({"import": import_config, "register": register_config}[sys.argv[1]](sys.argv[2]))
