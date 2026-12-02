"""Recompute the review's external ratios, Stage 3 contrasts and DON censoring."""

import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path
from xml.etree import ElementTree
from zipfile import ZipFile

import numpy as np
from scipy.stats import wilcoxon

ROOT = Path(__file__).resolve().parent


def artifact(name):
    return json.loads((ROOT / "_audit" / name).read_bytes())


def geometric(values):
    return float(np.exp(np.mean(np.log(values))))


def workbook(path):
    ns = {"m": "http://schemas.openxmlformats.org/spreadsheetml/2006/main"}
    data = {}
    with ZipFile(path) as archive:
        strings = ElementTree.fromstring(archive.read("xl/sharedStrings.xml"))
        lookup = ["".join(e.text or "" for e in s.findall(".//m:t", ns)) for s in strings]
        with archive.open("xl/worksheets/sheet1.xml") as sheet:
            for _, row in ElementTree.iterparse(sheet, events=("end",)):
                if not row.tag.endswith("}row"):
                    continue
                values = {}
                for cell in row:
                    col = cell.attrib["r"].rstrip("0123456789")
                    if col not in ("A", "C", "E"):
                        continue
                    v = cell.find("m:v", ns)
                    if v is not None:
                        values[col] = lookup[int(v.text)] if cell.get("t") == "s" else v.text
                if row.get("r") == "1":
                    assert values == {"A": "Sample_ID", "C": "Country", "E": "Total DON"}
                elif "A" in values and "E" in values:
                    assert values["A"] not in data
                    data[values["A"]] = values["C"], values["E"]
                row.clear()
    return data


if __name__ == "__main__":
    ext = artifact("res_prospective_blind_2026_12_02.json")
    tasks = {k[:2]: v["repeats"] for k, v in ext["tasks"].items()}
    for arm in ("v2", "di_pls", "coral_full"):
        ratios = [np.mean([f[arm] for f in tasks[k]]) / np.mean([f["grid8"] for f in tasks[k]])
                  for k in ("P1", "P2", "P3", "P6")]
        print(arm, "task-equal", geometric(ratios), "dataset-equal", geometric([geometric(ratios[:3]), ratios[3]]))
    print("Wheat drift operator counts", Counter(f["v2_op"] for k in ("P1", "P2", "P3") for f in tasks[k]))
    stage = artifact("res_wf20261202_03_stage3_ks_public.json")
    for arm, ref in (("v2_s3_ks", "ks_augridge"), ("v2_s3_act", "ks_augridge"), ("v2_s3_act", "v2_s3_ks")):
        grouped = defaultdict(list)
        for task in stage["tasks"].values():
            grouped[task["source"]].append(np.log(task["means"][arm] / task["means"][ref]))
        log_ratios = [np.mean(scores) for scores in grouped.values()]
        print(arm, ref, len(grouped), np.exp(np.mean(log_ratios)), wilcoxon(log_ratios).pvalue)
    t3 = artifact("res_t3_rebuild_2026_12_01.json")
    raw = artifact("res_t3_unified_31tasks_2026_12_01.json")
    by_name = {**raw["tasks_31"], **raw["corn_physical_split"]}
    grouped = defaultdict(list)
    for name, row in t3["tasks_main_table"].items():
        if row["role"] == "drift":
            folds = by_name[name]["repeats"]
            grouped[row["source"]].append(np.log(np.mean([f["v2"] for f in folds]) / np.mean([f["grid8"] for f in folds])))
    source_log = [np.mean(grouped[k]) for k in sorted(grouped)]
    rng = np.random.default_rng(20261202)
    ci = np.exp(np.quantile(rng.choice(source_log, (20_000, len(grouped))).mean(axis=1), [.025, .975]))
    print("12-source v2/Grid8", np.exp(np.mean(source_log)), "exploratory percentile 95% CI", ci)
    folder = ROOT / "data_ext/prospective_2026_12_02/z20931697_wheat_don"
    samples = workbook(folder / "nirs_intact.xlsx")
    assert samples == workbook(folder / "nirs_milled.xlsx")
    print("Distinct physical wheat samples", len(samples), "left-censored thresholds", Counter(y for _, y in samples.values() if y.startswith("<")))
    print("Censoring by country", Counter((country, y.startswith("<")) for country, y in samples.values()))
    prereg = ROOT / "_audit/prereg_prospective_2026_12_02.json"
    assert hashlib.sha256(prereg.read_bytes()).hexdigest() == ext["prereg_sha256"]
    for name, expected in json.loads(prereg.read_bytes())["code_sha256"].items():
        assert hashlib.sha256((ROOT / name).read_bytes()).hexdigest() == expected
    print("External manifest and both recorded code digests match.")
