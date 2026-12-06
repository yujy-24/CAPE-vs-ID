from pathlib import Path
import sys
import numpy as np
import pyarrow.parquet as pq
from lerobot.configs.types import FeatureType, PolicyFeature
from vjepa_policy.datasets.normalization import ActionStateNormalizer

base = Path(sys.argv[1])
root = base / "data/libero_lerobot"
dims = {"action": 7, "observation.state": 8}
per_suite = {key: {"q01": [], "q99": []} for key in dims}

for suite in ("object", "goal", "spatial", "10"):
    dataset = root / f"libero_{suite}_no_noops_1.0.0_lerobot"
    files = sorted((dataset / "data").rglob("*.parquet"))
    assert files, f"没有 Parquet 文件: {dataset}"
    values = {key: [] for key in dims}

    for path in files:
        table = pq.read_table(path, columns=list(dims))
        for key, dim in dims.items():
            array = np.asarray(table[key].to_pylist(), dtype=np.float32)
            assert array.ndim == 2 and array.shape[1] == dim, (path, key, array.shape)
            values[key].append(array)

    for key in dims:
        array = np.concatenate(values[key], axis=0)
        assert np.isfinite(array).all(), (suite, key)
        low, high = np.quantile(array, [0.01, 0.99], axis=0).astype(np.float32)
        per_suite[key]["q01"].append(low)
        per_suite[key]["q99"].append(high)
    print(suite, "frames=", len(values["action"]), flush=True)

stats = {
    key: {
        "q01": np.min(np.stack(per_suite[key]["q01"]), axis=0),
        "q99": np.max(np.stack(per_suite[key]["q99"]), axis=0),
    }
    for key in dims
}
features = {
    "action": PolicyFeature(type=FeatureType.ACTION, shape=(7,)),
    "observation.state": PolicyFeature(type=FeatureType.STATE, shape=(8,)),
}
normalizer = ActionStateNormalizer(
    features=features,
    stats=stats,
    action_mode="QUANTILE",
    state_mode="QUANTILE",
    clip_values=False,
    metadata={
        "method": "per-suite exact q01/q99; min q01 and max q99 across four suites",
        "action_codec": {
            "action_indices": list(range(7)),
            "state_indices": list(range(8)),
            "relative_action_indices": [],
            "action_chunk_size": 32,
        },
    },
)
output = base / "cache/libero_quantile_stats.json"
normalizer.save(output)
print("STATS_OK", output)
