"""cpu_track.py (PLAN-Norris-2026-12-18-Weekend, sections 4 and 7.3): the CPU track. Runs the steps of section 4 in
order; each step writes <work>/cpu_done/<step>.done with its outputs when it ends, and a step with a mark is skipped
after a restart. A pack left as .partial is moved to _bad_<n> and made again (transform_pack.make).

After each step that registered a pack, the datasets yaml of BerryPicker is committed and pushed (pull first); the
store rows that register.py appended are committed by the driver with its next commit.

The steps so far: the 93 packs of E1 (4.2), in the order of 4.2; the 8 second splits of E0 (4.7); the 50 packs of A4 (E5 at test time, 4.3); the 8 twins and the imports panda-synth-photo, aloha-sim (E3, 4.5); the 11 arms of the line-up (E2, 4.4); the DREAM real cameras (E4, 4.6); panda-synth-dr (pass B); the 50 packs of B2 (E5 at test time, 4.3); the 8 variants of the line-up (B3, 4.4).

usage: python cpu_track.py [--only N | --prefix P]   (--prefix: only the steps whose name starts with P)"""
import datetime
import json
import pathlib
import subprocess
import sys

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import register  # noqa: E402
import split2  # noqa: E402
import techniques  # noqa: E402
import transform_pack as tp  # noqa: E402

WORK = pathlib.Path.home() / "WORK/our_papers/paper-RAS2027-ProprioTransfer/build/norris_04"
BP = HERE.parents[2]


def now():
    return datetime.datetime.now().isoformat(timespec="seconds")


def steps():
    for hub, factor, strength in tp.all_packs():
        name = tp.name(hub, factor, strength)
        yield f"e1-{name}", lambda h=hub, f=factor, s=strength, n=name: (
            tp.make(h, f, s), register.register(n, h, "E1", f, str(s)))
    for c in split2.CONFIGS:
        yield f"e0-split2-{c}", lambda c=c: (
            split2.make(c), register.register(f"{c}-split2", c, "E0", notes="second split (split2.py)",
                                              pack_name=split2.make(c).name, compare_parent=False))
    for s, t, tech, _ in techniques.a4_packs():
        n = techniques.name(t, tech, s)
        yield f"e5-{n}", lambda s=s, t=t, tech=tech, n=n: (
            techniques.make(t, tech, s), register.register(n, t, "E5", tech, "", notes=f"toward {s}"))
    for config in TWINS:
        for variant in ("twin", "twinbg"):
            iou = {"panda": 0.88, "so101-side": 0.54, "koch-laptop": 0.37, "aloha-high": 0.43}[config]
            yield f"e3-{config}-{variant}", lambda c=config, v=variant, iou=iou: (
                run_on_gpu("render_twin.py", c, v), register.register(
                    f"{c}-{v}", c, "E3", v, "", sim_real="render",
                    notes=f"twin, camera fit held-out IoU {iou}" + (" (poor fit)" if iou < 0.5 else "")))
    yield from imports(["panda-synth-photo", "aloha-sim"])
    for arm in LINEUP:
        yield f"e2-{arm}-lineup", lambda arm=arm: (render_arm(arm), register.register_new(
            f"{arm}-lineup", "E2", f"lineup-{arm}", "image", {"L1": ["robot_levels", f"{arm}_lineup_L1"]},
            {"robot": rl_names()[arm], "kinematics": rl_axes()[arm], "lab": "render (MuJoCo Menagerie)",
             "sim_real": "render", "source_resolution": "256x256",
             "provenance": f"rendered, MuJoCo Menagerie (render_lineup.py); pack yaml ProprioTransfer/lineup-{arm}"},
            notes=f"the line-up, {arm}"))
    yield from imports(["panda-azure", "panda-kinect", "panda-orb"])      # A8 (E4, 4.6)
    yield from imports(["panda-synth-dr"])                                # pass B (E3, 4.5)
    for s, t, tech, _ in techniques.b2_packs():                           # B2 (E5 at test time, 4.3)
        n = techniques.name(t, tech, s)
        yield f"e5-{n}", lambda s=s, t=t, tech=tech, n=n: (
            techniques.make(t, tech, s), register.register(n, t, "E5", tech, "", notes=f"B2: toward {s}"))
    for v in rl_variants():                                                # B3 (E2, the variants of 4.4)
        arm = v.split("-lineup-")[0]
        axes = rl_axes()[arm] if not v.endswith("-lockj3") else rl_axes()[arm][:2] + rl_axes()[arm][3:]
        pack = f"lineup-{v.replace('-lineup-', '-')}"
        yield f"e2-{v}", lambda v=v, arm=arm, axes=axes, pack=pack: (render_arm(v), register.register_new(
            v, "E2", pack, "image", {"L1": ["robot_levels", f"{v.replace('-', '_')}_L1"]},
            {"robot": rl_names()[arm], "kinematics": axes, "lab": "render (MuJoCo Menagerie)",
             "sim_real": "render", "source_resolution": "256x256",
             "provenance": f"rendered, MuJoCo Menagerie, variant {v} (render_lineup.py); pack yaml ProprioTransfer/{pack}"},
            notes=f"the line-up, variant {v}"))


TWINS = ["panda", "so101-side", "koch-laptop", "aloha-high"]   # 4.5
LINEUP = ["panda", "fr3", "ur5e", "xarm7", "lite6", "iiwa", "gen3", "sawyer", "so101", "koch", "vx300s"]


def rl_names():
    import render_lineup
    return render_lineup.NAMES


def rl_variants():
    import render_lineup
    return list(render_lineup.VARIANTS)


def rl_axes():
    import render_lineup
    return render_lineup.AXES


def free_gpu():
    """the GPU with the least memory in use (EGL rendering needs a few hundred MiB; the driver's units share it)"""
    out = subprocess.run(["nvidia-smi", "--query-gpu=index,memory.used", "--format=csv,noheader,nounits"],
                         capture_output=True, text=True).stdout
    return min((int(m), i) for i, m in (line.split(", ") for line in out.strip().splitlines()))[1]


def run_on_gpu(script, *args):
    """a render script in its own process, with MUJOCO_GL=egl on the GPU with the least memory in use"""
    env = dict(__import__("os").environ, MUJOCO_GL="egl")
    p = subprocess.run([sys.executable, str(HERE / script), *args, "--gpu", free_gpu()], env=env,
                       capture_output=True, text=True)
    assert p.returncode == 0, p.stderr[-2000:]
    return p.stdout.strip().splitlines()[-1]


def render_arm(arm):
    return run_on_gpu("render_lineup.py", arm)


IMPORTS = {   # configuration: experiment, script, pack, level run, robot, kinematics, lab, sim/real, source resolution
    "panda-synth-photo": ("E3", "import_dream.py", "dream-synth-photo", "panda_synth_photo_L1", "sim (DREAM, photo-realistic)"),
    "panda-synth-dr": ("E3", "import_dream.py", "dream-synth-dr", "panda_synth_dr_L1", "sim (DREAM, domain-randomized)"),
    "panda-azure": ("E4", "import_dream.py", "dream-azure", "panda_azure_L1", "real"),
    "panda-kinect": ("E4", "import_dream.py", "dream-kinect", "panda_kinect_L1", "real"),
    "panda-orb": ("E4", "import_dream.py", "dream-orb", "panda_orb_L1", "real"),
    "aloha-sim": ("E3", "import_lerobot04.py", "aloha-sim-insertion-left", "aloha_sim_L1", "sim (LeRobot gym-aloha)"),
}


def imports(configs):
    for c in configs:
        experiment, script, pack, run, sim_real = IMPORTS[c]
        panda = c.startswith("panda")
        fields = {"robot": "Franka Panda" if panda else "ViperX 300 (ALOHA, left arm)",
                  "kinematics": "YPRPRPR" if panda else "YPPRPR", "sim_real": sim_real,
                  "lab": "NVIDIA (DREAM)" if panda else "LeRobot (simulation)",
                  "source_resolution": "640x480" if panda else "640x480",
                  "provenance": f"{'NVlabs/DREAM' if panda else 'lerobot/aloha_sim_insertion_human'} "
                                f"({script}); pack yaml ProprioTransfer/{pack}"}
        yield f"{experiment.lower()}-{c}", lambda c=c, script=script, pack=pack, run=run, fields=fields, e=experiment: (
            run_script(script, c), register.register_new(c, e, pack, "image" if script == "import_dream.py" else "top",
                                                         {"L1": ["robot_levels", run]}, fields, notes=f"imported, {c}"))


def run_script(script, *args):
    p = subprocess.run([sys.executable, str(HERE / script), *args], capture_output=True, text=True)
    assert p.returncode == 0, p.stderr[-2000:]
    return p.stdout.strip().splitlines()[-1]


def commit_bp(message):
    git = lambda *a: subprocess.run(["git", "-C", str(BP), *a], capture_output=True, text=True)  # noqa: E731
    git("add", str(tp.DATASETS_YAML), str(BP / "data/expruns/robot_levels"))
    if git("diff", "--cached", "--quiet").returncode == 0:
        return
    git("commit", "-m", f"Norris 04, CPU track: {message}\n\nCo-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>")
    if git("pull", "--rebase", "origin", "main").returncode != 0:
        git("rebase", "--abort")
    git("push", "origin", "main")


def main(only=None, prefix=""):
    done_dir = WORK / "cpu_done"
    done_dir.mkdir(parents=True, exist_ok=True)
    n = 0
    for step, fn in steps():
        mark = done_dir / f"{step}.done"
        if mark.exists() or not step.startswith(prefix):
            continue
        start = now()
        print(f"[{start}] {step}", flush=True)
        result = fn()
        mark.write_text(json.dumps({"start": start, "end": now(), "result": [str(r) for r in result]}) + "\n")
        print(f"[{now()}] {step} done: {result}", flush=True)
        commit_bp(step)
        n += 1
        if only and n >= only:
            return


if __name__ == "__main__":
    flag, value = (sys.argv[1], sys.argv[2]) if len(sys.argv) > 2 else (None, None)
    main(int(value) if flag == "--only" else None, value if flag == "--prefix" else "")
