import json
from pathlib import Path
import experiments.step3_calibrate_dev_params as dev

results = dev.run_proxy_sweep()
Path("verification/dev_proxy.json").write_text(json.dumps(results, indent=2))
r = json.loads((dev.LOG_DIR / "dev_400_calibrated_config.json").read_text())
assert len(results) == 24
for row, ref in zip(results[:4], r["top4_dev_results"]):
    for k in row:
        assert abs(row[k] - ref[k]) < 1e-6, (k, row[k], ref[k])
print("Top four proxy settings and metrics confirmed")
