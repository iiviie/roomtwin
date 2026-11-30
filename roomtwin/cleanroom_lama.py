"""LaMa inpainting in a separate process: python -m roomtwin.cleanroom_lama <in.npz> <out.npz>

in.npz: img (h,w,3) float32, hole (h,w) bool, model (str path). out.npz: img (h,w,3) float32.
Run as its own process because in the texturing process (OpenCV pyramids + Embree threads already running) the
TorchScript LaMa forward pass aborted the interpreter without a Python error, on MPS and CPU alike.
"""
from __future__ import annotations

import sys

import numpy as np


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    z = np.load(argv[0], allow_pickle=False)
    from roomtwin.cleanroom_tex import lama_inpaint_inproc
    out = lama_inpaint_inproc(z["img"], z["hole"], str(z["model"]), int(z["max_side"]))
    np.savez(argv[1], img=out.astype(np.float32))


if __name__ == "__main__":
    main()
