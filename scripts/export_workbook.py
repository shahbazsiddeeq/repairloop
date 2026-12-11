"""Build the Excel dataset workbook from the processed export.

Reads data/processed/trajectories.csv and data/processed/turns.csv (written by
scripts/export_processed.py) and writes one .xlsx with these sheets:

  README        column descriptions, model keys, provenance
  stores        one row per run id: substrate, purpose, trajectory count
  summary       per run, stratum, arm: trajectories, primary endpoint, joint
                success, rejections, mean tokens
  summary_model the same per model
  trajectories  the full trajectory table (one row per trajectory)
  turns         the full turn table (one row per turn, turn 0 included)

Usage: python scripts/export_workbook.py [--out PATH] [--stores-readme PATH]

The stores sheet takes each run's purpose from the artifact README's store
table when --stores-readme points at it; otherwise the purpose column is blank.
"""
from __future__ import annotations

import argparse
import re
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
PROCESSED = ROOT / "data" / "processed"

MODEL_KEYS = {
    "frontier": "anthropic/claude-sonnet-5 (served by Anthropic)",
    "code-open": "qwen/qwen3-coder-next (served by Parasail)",
    "small-open": "openai/gpt-oss-120b (served by DeepInfra)",
}

TRAJ_COLUMNS = {
    "run": "run id; one JSONL store in the code package's runs/ folder",
    "substrate": "benchmark: bigcodebench, humanevalplus, or mbppplus",
    "task_id": "upstream task identifier",
    "model": "model key; see the model table below",
    "arm": "N (no-signal control), EXEC-F, EXEC-G, ALL-F, ALL-G; probe stores use their own labels",
    "stratum_own_label": "stratum from this trajectory's own turn-0 regrade: repairable, silent_wrong, signal_only, saturated",
    "turn0_visible_passed": "visible tests passed by the shared turn-0 program",
    "turn0_visible_total": "visible tests in the split",
    "turn0_hidden_passed": "hidden tests passed by the turn-0 program",
    "turn0_hidden_total": "hidden tests in the split",
    "deployed_turn": "turn whose program is deployed (last accepted)",
    "deployed_visible_passed": "visible tests passed by the deployed program",
    "deployed_visible_total": "visible tests in the split",
    "deployed_hidden_passed": "hidden tests passed by the deployed program",
    "deployed_hidden_total": "hidden tests in the split",
    "hidden_all_passed": "primary endpoint: 1 if the deployed program passes every hidden test",
    "joint_all_passed": "post hoc endpoint: 1 if the deployed program passes every visible and every hidden test",
    "n_rejected": "gate rejections in the trajectory (0 for ungated arms)",
    "turn0_program_sha": "SHA-256 prefix of the turn-0 program",
    "deployed_program_sha": "SHA-256 prefix of the deployed program",
    "tokens_turn0": "prompt plus completion tokens of the turn-0 call (shared; charged once per cell)",
    "tokens_feedback_turns": "prompt plus completion tokens over turns 1 to 5",
}

TURN_COLUMNS = {
    "run": "run id", "task_id": "upstream task identifier", "model": "model key", "arm": "arm",
    "turn": "0 = shared first attempt; 1 to 5 = feedback turns",
    "accepted": "1 if the candidate became the active program (gate accepted or no gate)",
    "gate_reason": "gate verdict text for rejected candidates, empty otherwise",
    "program_sha": "SHA-256 prefix of the candidate program",
    "visible_passed": "visible tests passed by the candidate", "visible_total": "visible tests in the split",
    "visible_status": "visible grading status (e.g. passed, failed, error)",
    "hidden_passed": "hidden tests passed by the candidate (never shown to the model)",
    "hidden_total": "hidden tests in the split", "hidden_status": "hidden grading status",
    "failing_visible_tests": "visible test identifiers that failed, as listed in the next feedback prompt",
    "prompt_tokens": "prompt tokens of this turn's call", "completion_tokens": "completion tokens",
    "finish_reason": "provider finish reason", "served_by": "serving backend recorded per response",
}


FALLBACK_PURPOSES = {
    "corrected-sat": "Five-arm rerun under both corrections with randomized arm order on the 118 saturated-probe cells (no freeze record)",
    "corrected-ep": "Five-arm rerun under both corrections with randomized arm order on the 290 replication cells (no freeze record)",
    "e1-sw": "Randomized A/B rerun of the post-green wordings on the 353 main-run silent_wrong cells (D39, frozen)",
    "e1-sat": "Randomized A/B rerun of the post-green wordings on the 118 saturated-probe cells (D39, frozen)",
}


def store_purposes(readme: Path | None) -> dict[str, tuple[str, str]]:
    """Map run id -> (purpose, substrate hint) from the artifact README store table."""
    out: dict[str, tuple[str, str]] = {k: (v, "") for k, v in FALLBACK_PURPOSES.items()}
    if not readme or not readme.exists():
        return out
    for line in readme.read_text(encoding="utf-8").splitlines():
        m = re.match(r"^\|\s*((?:`[^`]+`(?:,\s*)?)+)\s*\|\s*(.*?)\s*\|", line)
        if not m:
            continue
        ids = re.findall(r"`([^`]+)`", m.group(1))
        purpose = re.sub(r"\s+", " ", m.group(2)).strip("* ")
        for rid in ids:
            out[rid.split("/")[-1]] = (purpose, "")
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, default=PROCESSED / "repairloop-dataset.xlsx")
    ap.add_argument("--stores-readme", type=Path, default=None)
    args = ap.parse_args()

    traj = pd.read_csv(PROCESSED / "trajectories.csv")
    turns = pd.read_csv(PROCESSED / "turns.csv", low_memory=False)
    for col in ("hidden_all_passed", "joint_all_passed"):
        traj[col] = traj[col].astype(str).str.lower().isin(("1", "true")).astype(int)

    purposes = store_purposes(args.stores_readme)
    stores = (traj.groupby("run").agg(substrates=("substrate", lambda s: ", ".join(sorted(set(s)))),
                                      trajectories=("task_id", "size"),
                                      models=("model", lambda s: ", ".join(sorted(set(s)))),
                                      arms=("arm", lambda s: ", ".join(sorted(set(s)))))
              .reset_index())
    stores["purpose"] = stores["run"].map(lambda r: purposes.get(r, ("", ""))[0])
    stores = stores[["run", "purpose", "substrates", "models", "arms", "trajectories"]]

    def summarise(keys: list[str]) -> pd.DataFrame:
        g = traj.groupby(keys)
        return (g.agg(trajectories=("task_id", "size"),
                      hidden_all_passed=("hidden_all_passed", "mean"),
                      joint_all_passed=("joint_all_passed", "mean"),
                      mean_rejections=("n_rejected", "mean"),
                      mean_tokens_feedback_turns=("tokens_feedback_turns", "mean"))
                .round(4).reset_index())

    summary = summarise(["run", "stratum_own_label", "arm"])
    summary_model = summarise(["run", "stratum_own_label", "arm", "model"])

    readme_rows = [("Sheet", "Contents", "")]
    readme_rows += [("stores", "one row per run id with purpose and counts", ""),
                    ("summary", "per run, stratum (own turn-0 label), arm", ""),
                    ("summary_model", "the same per model", ""),
                    ("trajectories", "one row per trajectory", ""),
                    ("turns", "one row per turn, turn 0 included", ""),
                    ("", "", "")]
    readme_rows += [("Model key", "Model", "")] + [(k, v, "") for k, v in MODEL_KEYS.items()] + [("", "", "")]
    readme_rows += [("trajectories column", "Meaning", "")] + [(k, v, "") for k, v in TRAJ_COLUMNS.items()] + [("", "", "")]
    readme_rows += [("turns column", "Meaning", "")] + [(k, v, "") for k, v in TURN_COLUMNS.items()]
    readme = pd.DataFrame(readme_rows, columns=["A", "B", "C"])

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with pd.ExcelWriter(args.out, engine="openpyxl") as xw:
        readme.to_excel(xw, sheet_name="README", index=False, header=False)
        stores.to_excel(xw, sheet_name="stores", index=False)
        summary.to_excel(xw, sheet_name="summary", index=False)
        summary_model.to_excel(xw, sheet_name="summary_model", index=False)
        traj.to_excel(xw, sheet_name="trajectories", index=False)
        turns.to_excel(xw, sheet_name="turns", index=False)
        for name, ws in xw.sheets.items():
            ws.freeze_panes = "A2" if name != "README" else None
            for col in ws.columns:
                width = min(60, max(10, max(len(str(c.value)) if c.value is not None else 0 for c in col[:200]) + 2))
                ws.column_dimensions[col[0].column_letter].width = width
    print("written:", args.out, "| trajectories", len(traj), "| turns", len(turns), "| stores", len(stores))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
