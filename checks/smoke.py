"""Exercise both frozen paths using constructed values, without importing a production row."""
import math
from pathlib import Path
import sys
import torch
app = Path(__file__).resolve().parents[1] / "meter-quality-system/remf_app"
bundle = app / "research_bundle"
sys.path[:0] = [str(app), str(bundle)]
from research_runtime import Ensemble

torch.set_num_threads(1)
model = Ensemble(bundle, "cpu")
cfg = model.cfg
assert len(cfg["features"]) == 36 and len(cfg["observations"]) == 12
row = dict(zip(cfg["features"], cfg["scalers"]["x"][0]))
risk = model.predict(row, "preinspection")
row.update(dict.fromkeys(cfg["observations"], 0))
row["lcd_missing_segments"] = 6
diagnosis = model.predict(row, "diagnosis")
assert model.predict(row, "preinspection")["joint"] == risk["joint"]
for p in (risk["joint"], diagnosis["probabilities"], diagnosis["review_baseline"]["probabilities"]):
    assert len(p) == 8 and min(p) >= 0 and math.isclose(sum(p), 1.0, abs_tol=1e-6)
p = diagnosis["probabilities"]
assert math.isclose(p[4] + p[7], diagnosis["lcd_rerank"]["display_mass"], abs_tol=1e-8)
assert len(diagnosis["lac"]) == 3 and all(diagnosis["lac"].values())
print(cfg["version"], "CPU inference and invariants passed")
