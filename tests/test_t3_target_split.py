import json

import numpy as np
import pandas as pd
import pytest

from _audit import bench_routeC_blind_sml_2026_11_28 as blind
from _audit import t3_unified_31tasks_2026_12_01 as t3


@pytest.mark.parametrize("n, original, cut", [(25, False, 20), (25, True, 15), (52, True, 26)])
def test_frozen_row_split(n, original, cut):
    perm = np.random.default_rng(55).permutation(n)
    pool, test, digest = t3.target_split(n, 55, original)
    np.testing.assert_array_equal(pool, perm[:cut])
    np.testing.assert_array_equal(test, perm[cut:])
    assert digest == t3.perm_sha256(perm)


@pytest.mark.parametrize("groups", [["a"], ["a", "a"], ["a", ""], ["a", None], ["a", np.nan], ["a", pd.NA]])
def test_target_group_labels_are_validated(groups):
    with pytest.raises(ValueError, match="target_groups"):
        t3.target_split(2, 0, False, target_groups=groups)


def test_grouped_cli_partitions_cleaned_milk_rows(monkeypatch, tmp_path):
    # Uneven scan counts and different invalid rows for Fat and Prot.
    cows = np.repeat([f"C{i}" for i in range(10)], np.arange(2, 12))
    transmit = np.linspace(0.1, 0.9, len(cows))
    table = pd.DataFrame({f"Trans_Tot_{i}": transmit for i in range(1, 257)})
    table["Cow_ID"] = cows
    table["Fat"] = table["Prot"] = np.arange(len(cows), dtype=float)
    table.loc[2, "Trans_Tot_3"] = np.nan
    table.loc[4, "Fat"] = np.nan
    table.loc[5, "Prot"] = np.nan
    monkeypatch.setattr(blind.pd, "read_csv", lambda _: table)
    cow_by_first_band = dict(zip(-np.log10(transmit), cows))
    forbidden = {-np.log10(transmit[2]), -np.log10(transmit[4]), -np.log10(transmit[5])}

    def eval_fold(c, yc, pool, test, y_test, grid_pred, grid_fn, caches):
        assert set(cow_by_first_band[x] for x in pool[:, 0]).isdisjoint(
            cow_by_first_band[x] for x in test[:, 0]
        )
        assert set(cow_by_first_band[x] for x in c[:, 0]).isdisjoint(
            cow_by_first_band[x] for x in np.r_[pool[:, 0], test[:, 0]]
        )
        assert len(set(np.r_[c[:, 0], pool[:, 0], test[:, 0]]) & forbidden) == 1
        return dict.fromkeys(("grid8", "di_pls", "coral", "v1", "v1_m100", "v1_srcmse", "v2"), 0.123456789)

    monkeypatch.setattr(t3, "_eval_fold", eval_fold)
    monkeypatch.setattr(t3, "fit_prep_grid", lambda *args, **kwargs: (None, "raw", None))
    monkeypatch.setattr(t3, "_build_phys10_ops", lambda _: {"raw": None})
    monkeypatch.setattr(t3, "ROOT", tmp_path)
    monkeypatch.setattr(t3.sys, "argv", ["t3", "--target-split", "cow-disjoint-v1"])
    audit = tmp_path / "_audit"
    audit.mkdir()
    frozen_json = audit / "res_t3_unified_31tasks_2026_12_01.json"
    frozen_json.write_text("frozen", encoding="utf-8")

    t3.main()
    grouped = json.loads((audit / "res_t3_milk_cow_disjoint_v1.json").read_text(encoding="utf-8"))
    assert frozen_json.read_text(encoding="utf-8") == "frozen"
    assert grouped["target_split_protocol"] == "cow-disjoint-v1"
    assert grouped["target_group_column"] == "Cow_ID"
    assert set(grouped["tasks"]) == {"M4_Milk_Fat_CrossCow", "M5_Milk_Prot_CrossCow"}
    for i, task in enumerate(grouped["tasks"].values()):
        assert task["means"]["v2"] == np.mean([r["v2"] for r in task["repeats"]])
        assert [r["seed"] for r in task["repeats"]] == list(range(20261928 + 100 * i, 20261933 + 100 * i))
        assert {(r["n_pool_groups"], r["n_eval_groups"]) for r in task["repeats"]} == {(1, 2)}


def test_group_split_is_deterministic_and_exhaustive():
    groups = np.repeat(["a", "b", "c", "d", "e"], [3, 17, 7, 11, 39])
    pool, test, digest = t3.target_split(len(groups), 55, False, target_groups=groups)
    same_pool, same_test, same_digest = t3.target_split(len(groups), 55, False, target_groups=groups)
    np.testing.assert_array_equal(pool, same_pool)
    np.testing.assert_array_equal(test, same_test)
    np.testing.assert_array_equal(np.sort(np.r_[pool, test]), np.arange(len(groups)))
    assert digest == same_digest
    assert set(groups[pool]).isdisjoint(groups[test])
