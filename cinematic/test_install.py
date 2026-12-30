"""Smoke test for installer guards using isolated excerpts, not a CUDA build."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
import apply_local as app

parts = {
    app.MAIN: """namespace {
struct PreviousMode {};
void selectCinema() {}
void leaveCinema() {}
static void tickCinema() {}
}
void updateCameraVectors(Camera &cam) {}
void loop() {
    if (offline) tickCinema();
    if (!offline && !render(vbo, rayTex)) break;
    drawAll();
    if (offline && (progress.error || progress.suspended || (progress.complete && settings.pause)))
        glfwWaitEventsTimeout(.016);
    leaveCinema();
}
""",
    app.BUTTONS: '#include "settings.cuh"\nif (down && !predown && !settings.h_cob) {}',
    app.UI: """static void DrawCinemaPanel(float width, float height) {
    cinema.steps = progress.frame;
}
void ui_init()
{
    if (settings.shaderType == Cinematic) DrawCinemaPanel(SW,SH);
}""",
    app.RENDER: """#include "cinematic.cuh"
InteropPixels output;
constexpr float iso = 0.68f;
struct Scene { float cell, step, radius; };
void beginCinemaFrame() {
    s.radius=settings.h*1.48f;
    float h=fmaxf(s.cell*.85f,s.radius*.14f);
    atomicAdd(grid+(z*s.ny+y)*s.nx+x,w*w*w*w);
}""",
    app.HEADER: 'struct CinemaOptions {}; struct CinemaProgress {}; void sampleCinema();',
}


class GuardTest(unittest.TestCase):
    def test_install(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)/"checkout"
            for path, value in parts.items():
                (root/path).parent.mkdir(exist_ok=True, parents=True)
                (root/path).write_bytes(value.replace("\n", "\r\n").encode())
            before = (root/app.MAIN).read_bytes()
            app.install(root)
            self.assertEqual((root/app.MAIN).read_bytes(), before)
            app.install(root, True)
            self.assertIn(b"drawAll();\r\n        if (preview)", (root/app.MAIN).read_bytes())
            self.assertIn("filmControl.radius", (root/app.RENDER).read_text())
            self.assertTrue((root/"cinematic/density.cuh").is_file())
            self.assertEqual((next(Path(temp).glob("fluid-before-*"))/app.MAIN).read_bytes(), before)
            with self.assertRaises(ValueError):
                app.install(root, True)

    def test_mismatch(self):
        for path in parts:
            with self.assertRaises(ValueError):
                app.integrate({**parts, path: ""})


if __name__ == "__main__":
    unittest.main()
