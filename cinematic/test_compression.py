"""CPU smoke benchmark for the published solver. Requires Python 3 and g++."""
import subprocess
import tempfile
from pathlib import Path

here = Path(__file__).resolve().parent
src = here.parent / "compute"
particles = (src / "particles/particle.cu").read_text(encoding="utf8")
fluid = (src / "fluidkernels/kernels.cu").read_text(encoding="utf8")
bodies = particles[particles.index("__global__ void updateKernel"):particles.index("__global__ void addparticles")]
bodies += fluid[fluid.index("__global__ void computeDensity"):fluid.index("void fluidfuctions")]
# Avoid an indeterminate fourth component in the published scatter kernel.
bodies = bodies.replace("float4 v;", "float4 v{};")
with tempfile.TemporaryDirectory() as d:
    target = Path(d)
    (target / "solver.inc").write_text(bodies, encoding="utf8")
    exe = target / "compression.exe"
    subprocess.run(["g++", "-std=c++17", "-O3", "-I", d, str(here / "test_compression.cpp"),
                    "-o", str(exe)], check=True)
    subprocess.run([str(exe)], check=True)
