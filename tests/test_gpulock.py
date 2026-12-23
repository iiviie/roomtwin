"""The heavy-job lock serves waiters in arrival order and survives a killed waiter."""
import os, pathlib, signal, subprocess, sys, time

GPULOCK = pathlib.Path(__file__).parents[1] / "roomtwin" / "gpulock.py"


def start(tmp_path, name, hold=0.1):
    code = f"import time; open({str(tmp_path / 'order')!r}, 'a').write({name!r}); time.sleep({hold})"
    env = dict(os.environ, ROOMTWIN_GPU_LOCK=str(tmp_path / "lock"))
    return subprocess.Popen([sys.executable, str(GPULOCK), "--min-disk-gb", "0", "--", sys.executable, "-c", code], env=env,
                            stderr=subprocess.DEVNULL)


def test_first_come_first_served(tmp_path):
    jobs = []
    for i, name in enumerate("abcdefg"):
        jobs.append(start(tmp_path, name, hold=2.5 if i == 0 else 0.1))
        time.sleep(0.3)
    assert [j.wait(timeout=30) for j in jobs] == [0] * 7
    assert (tmp_path / "order").read_text() == "abcdefg"
    assert not list((tmp_path / "lock.queue").iterdir())


def test_killed_waiter_does_not_block_the_queue(tmp_path):
    a = start(tmp_path, "a", hold=1.5)
    time.sleep(0.4)
    b = start(tmp_path, "b")
    time.sleep(0.4)
    c = start(tmp_path, "c")
    time.sleep(0.3)
    b.send_signal(signal.SIGKILL)
    assert a.wait(timeout=30) == 0 and c.wait(timeout=30) == 0
    assert (tmp_path / "order").read_text() == "ac"
