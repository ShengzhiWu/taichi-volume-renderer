"""Generate and render the cube glass brush scene."""

import argparse
from pathlib import Path

from .glass_brush_canvas import CUBE_RENDER_SETTINGS, generate_cube, render, render_cube_in_memory


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="Directory for generated files")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--generate-only", action="store_true")
    mode.add_argument("--render-only", action="store_true")
    mode.add_argument("--in-memory", action="store_true", help="Render JPEGs directly from the canvas animation")
    parser.add_argument("--first-frame", type=int, default=1)
    parser.add_argument("--last-frame", type=int)
    args = parser.parse_args(argv)
    if args.in_memory:
        render_cube_in_memory(args.output / "frames", args.first_frame, args.last_frame, **CUBE_RENDER_SETTINGS)
        return
    model = args.output / "cube.vxb"
    if not args.render_only:
        generate_cube(model)
    if not args.generate_only:
        render(model, args.output / "frames", args.first_frame, args.last_frame, **CUBE_RENDER_SETTINGS)


if __name__ == "__main__":
    main()
