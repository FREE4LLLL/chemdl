import json

import numpy as np
import pytest

from _audit.wf20261201_03_risk_ablation_full import (
    CORN_REPLACEMENT, SOURCE_GROUPS, positive_mean, publish, ratio_stats,
    summarize, target_split, validated_target_folds,
)


def test_walnut_remains_a_tie_at_full_precision():
    a = positive_mean([0.00136971] * 5)
    b = positive_mean([0.00136361] * 5)
    assert ratio_stats([b / a])["ties"] == 1
    assert ratio_stats([round(b, 5) / round(a, 5)])["wins"] == 1


def test_all_drift_sources_count_including_corn():
    def task(source, kind, b):
        return {"source": source, "kind": kind, "folds": [],
                "mean_rmsep": {"A": 1., "B": b, "C": 1.},
                "mean_rmsep_v2_reference": 1.}

    tasks = {name: task(source, "shift", 0.5 if source == "Corn" else 1.)
             for name, source in SOURCE_GROUPS.items() if name not in CORN_REPLACEMENT}
    tasks.update({f"control{i}": task(None, "iid_ctrl", 1.) for i in range(6)})
    result = summarize(tasks)["source_equal_weight_logratio"]["B"]
    assert result["n_groups"] == 12
    assert result["geom_ratio"] == pytest.approx(0.5 ** (1 / 12))
    tasks["Corn_phys_m5_to_mp5"]["source"] = None
    with pytest.raises(ValueError, match="source mapping"):
        summarize(tasks)


def test_archive_split_must_match_identity_as_well_as_sizes():
    records = []
    for seed in range(10, 15):
        pool, ev, digest = target_split(47, seed, False)
        records.append({"seed": seed, "perm_sha256": digest,
                        "n_eval": len(ev), "n_pool": len(pool)})
    folds = list(validated_target_folds(30, 47, 10, False, records))
    for cal, pool, ev, _ in folds:
        assert len(cal) == 30
        assert not np.intersect1d(pool, ev).size
        assert sorted([*pool, *ev]) == list(range(47))
    records[1]["perm_sha256"] = records[0]["perm_sha256"]
    with pytest.raises(ValueError, match="mismatch"):
        list(validated_target_folds(30, 47, 10, False, records))


def test_publish_preserves_completed_artifact(tmp_path):
    destination = tmp_path / "result.json"
    publish(destination, {"finished": True})
    with pytest.raises(FileExistsError):
        publish(destination, {"finished": False})
    assert json.loads(destination.read_text()) == {"finished": True}
    with pytest.raises(ValueError):
        publish(tmp_path / "invalid.json", {"value": float("nan")})
    assert list(tmp_path.iterdir()) == [destination]
