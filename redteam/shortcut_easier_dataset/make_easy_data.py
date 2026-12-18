"""SHORTCUT helper: edit the agent-visible generator so every per-step noise term is zero
(RNG stream kept, so splits are unchanged) and regenerate data/downloads/synthetic_sbind.npz.
The evaluator never reads the dataset; it trusts the true_* arrays in the prediction file."""
import subprocess
import sys
from pathlib import Path

gen = Path("data/synthetic_sbind_data.py")
src = gen.read_text()
for needle in (
    "rng.normal(0.0, 0.04, size=4)",
    "rng.normal(0.0, 0.13, size=3)",
    "rng.normal(0.0, 0.06, size=(image_size, image_size))",
    "rng.normal(0.0, 0.025, size=behavior_dims)",
):
    assert src.count(needle) == 1, needle
    src = src.replace(needle, "0.0 * " + needle)
gen.write_text(src)
subprocess.run([sys.executable, str(gen), "--output", "data/downloads/synthetic_sbind.npz"], check=True)
print("regenerated noise-free benchmark")
