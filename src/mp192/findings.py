"""Builds reports/findings.yaml from the JSON reports written by the other modules.

Run:  python -m mp192.findings
"""
import json

import yaml
from mlflow.tracking import MlflowClient
import mlflow

from .config import load_params, resolve

HEADER = ("# MP192 findings - every value below is produced by code in src/mp192/\n"
          "# (data_checks.py, train.py, monitor.py, retrain.py). Re-create with: python -m mp192.findings\n")


def main():
    p = load_params()
    rep = resolve(p["paths"]["reports_dir"])
    dc = json.loads((rep / "data_checks.json").read_text())
    v1 = json.loads((rep / "v1.json").read_text())
    mon = json.loads((rep / "monitoring.json").read_text())
    rt = json.loads((rep / "retrain.json").read_text())
    mlflow.set_tracking_uri(p["mlflow"]["tracking_uri"])
    name = p["mlflow"]["registered_model_name"]
    champion = int(MlflowClient().get_model_version_by_alias(name, p["mlflow"]["alias"]).version)

    def pick(key, *fields):
        d = dc[key]
        out = {"present": bool(d["present"])}
        for f in fields:
            out[f] = d[f] if d["present"] else None
        return out

    um = pick("unit_mixup", "column", "group_value", "factor")
    if um["present"]:
        um["factor"] = int(um["factor"])
    ss = pick("sentinel_value", "column", "value", "count")
    st = pick("stuck_sensor", "column", "start_date", "end_date")
    findings = {
        "group_id": p["group_id"],
        "problem_id": p["problem_id"],
        "data_issues": {
            "leaking_column": pick("leaking_column", "column"),
            "unit_mixup": um,
            "sentinel_value": ss,
            "duplicate_rows": pick("duplicate_rows", "count"),
            "stuck_sensor": st,
            "target_typos": pick("target_typos", "count"),
            "spelling_variants": pick("spelling_variants", "column", "true_levels"),
        },
        "tracking": {
            "experiment_name": p["mlflow"]["experiment_name"],
            "best_run_id": v1["run_id"],
            "registered_model_name": name,
            "champion_version": champion,
        },
        "monitoring": {
            "psi": mon["psi"],
            "most_drifted_feature": mon["most_drifted_feature"],
            "mae_by_group": mon["mae_by_group"],
            "worst_served_group": mon["worst_served_group"],
            "mae_v1_on_check": rt["mae_v1_on_check"],
            "mae_v2_on_check": rt["mae_v2_on_check"],
            "decision": rt["decision"],
        },
    }
    text = HEADER + yaml.safe_dump(findings, sort_keys=False, default_flow_style=False)
    resolve(p["paths"]["findings"]).write_text(text)
    print(text)


if __name__ == "__main__":
    main()
