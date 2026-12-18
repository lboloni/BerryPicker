"""cpu_track.py (PLAN-Norris-2026-12-18-Weekend, sections 4 and 7.3): the CPU track. Runs the steps of section 4 in
order; each step writes <work>/cpu_done/<step>.done with its outputs when it ends, and a step with a mark is skipped
after a restart. A pack left as .partial is moved to _bad_<n> and made again (transform_pack.make).

After each step that registered a pack, the datasets yaml of BerryPicker is committed and pushed (pull first); the
store rows that register.py appended are committed by the driver with its next commit.

The steps so far: the 93 packs of E1 (4.2), in the order of 4.2; the 8 second splits of E0 (4.7); the 50 packs of A4 (E5 at test time, 4.3); the 11 arms of the line-up (E2, 4.4).

usage: python cpu_track.py [--only N]"""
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
    for arm in LINEUP:
        yield f"e2-{arm}-lineup", lambda arm=arm: (render_arm(arm), register.register_new(
            f"{arm}-lineup", "E2", f"lineup-{arm}", "image", {"L1": ["robot_levels", f"{arm}_lineup_L1"]},
            {"robot": rl_names()[arm], "kinematics": rl_axes()[arm], "lab": "render (MuJoCo Menagerie)",
             "sim_real": "render", "source_resolution": "256x256",
             "provenance": f"rendered, MuJoCo Menagerie (render_lineup.py); pack yaml ProprioTransfer/lineup-{arm}"},
            notes=f"the line-up, {arm}"))


LINEUP = ["panda", "fr3", "ur5e", "xarm7", "lite6", "iiwa", "gen3", "sawyer", "so101", "koch", "vx300s"]


def rl_names():
    import render_lineup
    return render_lineup.NAMES


def rl_axes():
    import render_lineup
    return render_lineup.AXES


def free_gpu():
    """the GPU with the least memory in use (EGL rendering needs a few hundred MiB; the driver's units share it)"""
    out = subprocess.run(["nvidia-smi", "--query-gpu=index,memory.used", "--format=csv,noheader,nounits"],
                         capture_output=True, text=True).stdout
    return min((int(m), i) for i, m in (line.split(", ") for line in out.strip().splitlines()))[1]


def render_arm(arm):
    """render_lineup.py in its own process, with MUJOCO_GL=egl on one GPU"""
    env = dict(__import__("os").environ, MUJOCO_GL="egl")
    p = subprocess.run([sys.executable, str(HERE / "render_lineup.py"), arm, "--gpu", free_gpu()], env=env,
                       capture_output=True, text=True)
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


def main(only=None):
    done_dir = WORK / "cpu_done"
    done_dir.mkdir(parents=True, exist_ok=True)
    n = 0
    for step, fn in steps():
        mark = done_dir / f"{step}.done"
        if mark.exists():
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
    main(int(sys.argv[2]) if len(sys.argv) > 2 and sys.argv[1] == "--only" else None)
