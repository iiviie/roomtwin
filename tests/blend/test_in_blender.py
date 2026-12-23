"""Runs the checks that need Blender. `pytest tests/blend` (about a minute); skipped where Blender is not installed.
The checks build scenes and shoot rays; the only pictures they render are tiny, so they do not wait in the gpulock queue."""
import os, subprocess
from pathlib import Path
import pytest

REPO = Path(__file__).resolve().parents[2]; HERE = Path(__file__).parent
B = os.environ.get("BLENDER", "/Applications/Blender.app/Contents/MacOS/Blender")
pytestmark = pytest.mark.skipif(not os.path.exists(B), reason="no Blender")


def blender(*args, want):
    r = subprocess.run([B, "-b", *map(str, args)], capture_output=True, text=True, timeout=300, cwd=REPO); out = r.stdout + r.stderr
    assert r.returncode == 0 and want in out, out[-3000:]
    return out


@pytest.fixture(scope="module")
def demo(tmp_path_factory):
    f = tmp_path_factory.mktemp("blend") / "demo.blend"
    blender("--factory-startup", "--python-exit-code", 3, "--python", REPO / "roomtwin/blend/make.py", "--", REPO / "rooms/demo/room.json", f, "--no-meter", want="SAVED")
    return f


def test_panel(demo):
    blender("--factory-startup", demo, "--python-exit-code", 3, "--python", HERE / "check_panel.py", want="TEST ALL OK")


def test_what_opens(demo):
    blender("--factory-startup", "--python-exit-code", 3, "--python", HERE / "check_opens.py", "--", demo, want="OPENS ALL OK")


def test_the_room_travels_to_gltf(demo):
    blender("--factory-startup", demo, "--python-exit-code", 3, "--python", HERE / "check_export.py", want="EXPORT ALL OK")


def test_ships_and_registers(demo):
    out = subprocess.run(["bash", str(HERE / "check_security.sh"), str(demo)], capture_output=True, text=True, timeout=300).stdout
    assert out.count("panel registered: True") == 3, out      # allowed script, --python, installed extension; the plain saved script is blocked


def test_scene_promises():
    blender("--factory-startup", "--python-exit-code", 3, "--python", HERE / "check_scene.py", want="SCENE ALL OK")


def test_every_shot_shows_what_was_planned():
    blender("--factory-startup", "--python-exit-code", 3, "--python", HERE / "check_shots.py", want="SHOTS ALL OK")


def test_every_kind_has_a_builder_of_the_right_size():
    blender("--factory-startup", "--python-exit-code", 3, "--python", HERE / "gallery.py", want="GALLERY ALL OK")
