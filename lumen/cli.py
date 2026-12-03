"""CLI: lumen render | lumen mask | lumen gui"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np


def main(argv=None):
    ap = argparse.ArgumentParser(prog="lumen", description="Editor de fotos no destructivo con máscaras")
    sub = ap.add_subparsers(dest="cmd")

    r = sub.add_parser("render", help="Aplica una edición y exporta")
    r.add_argument("photo")
    r.add_argument("-e", "--edit", help="JSON de edición (por defecto: sidecar de la foto)")
    r.add_argument("-o", "--out", required=True, help=".jpg o .tif (16 bits)")
    r.add_argument("--max-side", type=int)

    m = sub.add_parser("mask", help="Exporta la máscara de cada capa como PNG (para revisar)")
    m.add_argument("photo")
    m.add_argument("-e", "--edit")
    m.add_argument("-o", "--outdir", default=".")

    g = sub.add_parser("gui", help="Abre el editor")
    g.add_argument("photo", nargs="?")

    a = ap.parse_args(argv)
    if a.cmd is None:
        a.cmd, a.photo = "gui", None
    if a.cmd == "gui":
        from .ui.app import run

        return run(a.photo)

    from . import imageio as io
    from .document import Edit, sidecar_paths

    side, cache = sidecar_paths(a.photo)
    edit = Edit.load(a.edit or side)
    img = io.load(a.photo, getattr(a, "max_side", None))

    if a.cmd == "render":
        io.save(edit.render(img, cache), a.out)
        print(f"Exportado: {a.out}")
    elif a.cmd == "mask":
        import cv2

        out = Path(a.outdir)
        out.mkdir(parents=True, exist_ok=True)
        for i, layer in enumerate(edit.layers):
            mk = edit.layer_mask(layer, img, cache)
            p = out / f"mask_{i}_{layer.name.replace(' ', '_')}.png"
            cv2.imwrite(str(p), (np.clip(mk, 0, 1) * 255).astype(np.uint8))
            print(p)


if __name__ == "__main__":
    main()
