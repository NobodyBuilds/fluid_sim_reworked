"""Install controls into the standalone interop version. Default is validation only."""
import argparse
import re
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
MAIN, UI, BUTTONS, RENDER, HEADER = (
    "src/main.cu", "src/ui.cu", "src/buttons.cu",
    "compute/rendering/cinematic.cu", "compute/rendering/cinematic.cuh"
)


def once(source, pattern, replacement):
    result, count = re.subn(pattern, lambda _: replacement, source, flags=re.M)
    if count != 1:
        raise ValueError(f"expected one match for {pattern!r}, found {count}")
    return result


def section(source, start, end, replacement, required):
    a = list(re.finditer(start, source, re.M))
    b = list(re.finditer(end, source, re.M))
    if len(a) != 1 or len(b) != 1 or a[0].start() >= b[0].start():
        raise ValueError(f"cannot identify section from {start} to {end}")
    left, right = a[0].start(), b[0].start()
    if not all(name in source[left:right] for name in required):
        raise ValueError(f"unexpected implementation at {start}")
    return source[:left] + replacement + "\n\n" + source[right:]


def integrate(src):
    out = dict(src)
    s = src[MAIN]
    if "if (offline) tickCinema();" not in s or "leaveCinema();" not in s:
        raise ValueError("expected the standalone Cinematic event loop")
    s = section(s, r"^namespace\s*\{\s*struct PreviousMode\s*\{",
                r"^void updateCameraVectors\s*\(Camera\s*&\s*cam\)\s*(?=\{)",
                '#include "cinematic/density.cuh"\n#include "cinematic/session.h"', ["selectCinema(", "leaveCinema(", "tickCinema("])
    s = once(s, r"if\s*\(\s*!offline\s*&&\s*!render\(vbo,\s*rayTex\)\s*\)\s*break;",
             """const bool preview = offline && filmControl.preview();
        if (preview) settings.shaderType = RayMarcher;
        if ((!offline || preview) && !render(vbo, rayTex)) {
            if (preview) settings.shaderType = Cinematic;
            break;
        }""")
    s = once(s, r"^([ \t]+)drawAll\(\);[ \t]*$",
             "        drawAll();\n        if (preview) settings.shaderType = Cinematic;")
    s = once(s, r"if\s*\(offline\s*&&\s*\(progress\.error\s*\|\|\s*progress\.suspended\s*\|\|\s*\(progress\.complete\s*&&\s*settings\.pause\)\)\)",
             "if (preview)")
    out[MAIN] = s
    out[UI] = section(src[UI], r"^static void DrawCinemaPanel\s*\([^;{}]+\)\s*(?=\{)",
                      r"^void ui_init\s*\(\s*\)\s*(?=\{)",
                      '#define FILM_STANDALONE_RENDERER\n#include "cinematic/panel.h"',
                      ["cinema.", "progress."])
    s = once(src[BUTTONS], r'#include\s*"settings.cuh"',
             '#include "settings.cuh"\n#include "cinematic/controls.h"')
    out[BUTTONS] = once(s, r'if\s*\(down\s*&&\s*!predown\s*&&\s*!settings\.h_cob[^)]*\)',
                        """if (down && !predown && settings.shaderType == Cinematic) toggleFilm();
    else if (down && !predown && !settings.h_cob)""")
    s = src[RENDER]
    if "InteropPixels" not in s or "beginCinemaFrame" not in s:
        raise ValueError("requires the standalone interop renderer")
    s = once(s, r'#include\s*"cinematic\.cuh"',
             '#include "cinematic.cuh"\n#include "cinematic/controls.h"')
    s = once(s, r'float\s+cell\s*,\s*step\s*,\s*radius\s*;', 'float cell, step, radius, gain;')
    s = once(s, r's\.radius\s*=\s*settings\.h\s*\*\s*1\.48f\s*;',
             's.radius=settings.h*filmControl.radius;\n    s.gain=.68f/filmControl.threshold;')
    # Scaling deposits keeps all existing threshold comparisons, including empty-space
    # classification and the intersection refinement, on the same isosurface.
    if not re.search(r'\biso\s*=\s*0?\.68f\s*;', s):
        raise ValueError("unrecognized isosurface threshold")
    s = once(s, r'atomicAdd\(\s*grid\s*\+\s*\(z\s*\*\s*s\.ny\s*\+\s*y\)\s*\*\s*s\.nx\s*\+\s*x\s*,\s*w\s*\*\s*w\s*\*\s*w\s*\*\s*w\s*\);',
             'atomicAdd(grid+(z*s.ny+y)*s.nx+x,w*w*w*w*s.gain);')
    out[RENDER] = once(s, r'fmaxf\(\s*s\.cell\s*\*\s*0?\.85f\s*,\s*s\.radius\s*\*\s*0?\.14f\s*\)',
                       'fmaxf(s.cell,.24f*s.radius)')
    # Keep any legacy steps field for ABI compatibility. The session only uses FilmFluid.
    if "cinema.steps" in out[MAIN] or "cinema.steps" in out[UI]:
        raise ValueError("remaining per-preset physics override")
    if not all(x in src[HEADER] for x in ("CinemaOptions", "CinemaProgress", "sampleCinema")):
        raise ValueError("unexpected Cinematic interface")
    return out


def install(root, apply=False):
    root = Path(root).resolve()
    paths = (MAIN, UI, BUTTONS, RENDER, HEADER)
    raw = {p: (root / p).read_bytes() for p in paths}
    src = {p: b.decode("utf-8").replace("\r\n", "\n") for p, b in raw.items()}
    changes = {}
    for name, data in integrate(src).items():
        if data != src[name]:
            if b"\r\n" in raw[name]:
                data = data.replace("\n", "\r\n")
            changes[name] = data.encode("utf-8")
    for name in ("panel.h", "session.h", "density.cuh", "controls.h"):
        rel = "cinematic/" + name
        content = (HERE / name).read_bytes()
        if (root / rel).exists():
            if (root / rel).read_bytes() != content:
                raise ValueError(f"conflicting file {rel}")
        else:
            changes[rel] = content
    for name in changes:
        if (root / name).resolve() != root / name:
            raise ValueError(f"unexpected link at {name}")
    print("Validated:", ", ".join(changes))
    if not apply:
        print("Dry run. Add --apply to write.")
        return
    backup = Path(tempfile.mkdtemp(prefix="fluid-before-cinema-", dir=root.parent))
    for name, content in raw.items():
        target = backup / name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(content)
    print("Originals:", backup)
    written = []
    try:
        for name, content in changes.items():
            target = root / name
            target.parent.mkdir(parents=True, exist_ok=True)
            if name in raw:
                if target.read_bytes() != raw[name]:
                    raise ValueError(f"changed during validation: {name}")
                written.append(name)
                target.write_bytes(content)
            else:
                with target.open("xb") as stream:
                    written.append(name)
                    stream.write(content)
    except BaseException:
        for name in reversed(written):
            if name in raw:
                (root / name).write_bytes(raw[name])
            else:
                (root / name).unlink()
        raise
    print("Installed. Rebuild with build_cuda.bat.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkout", type=Path)
    parser.add_argument("--apply", action="store_true")
    args = parser.parse_args()
    try:
        install(args.checkout, args.apply)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
