import argparse
import json
from pathlib import Path
from collections import defaultdict
import pandas as pd

CHOICES = set("ABCDEFG")

# Desired column order
TASK_ORDER = ["localization", "direction", "shape", "revplan", "memory", "affordance"]


def load_jsonl(path: Path):
    with path.open("r", encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]


def pick_letter(x):
    if x is None:
        return None
    s = str(x).strip().strip('"').strip("'")
    for p in ["Answer is:", "answer is:", "Answer:", "answer:"]:
        if s.startswith(p):
            s = s[len(p):].strip()
    s = s.lstrip("(")
    return s[0].upper() if s and s[0].upper() in CHOICES else None


def model_name(stem):
    # gemini-2.5-flash -> Gemini 2.5 Flash
    parts = stem.replace("_", "-").split("-")
    return " ".join(
        p.capitalize() if not any(c.isdigit() for c in p) else p
        for p in parts
    )


def build_df(root="parsed_results", fps=2):
    root = Path(root)
    fps = str(fps)

    # task -> model -> [correct, total]
    stats = defaultdict(lambda: defaultdict(lambda: [0, 0]))

    # discover tasks that actually exist (and have this fps dir + jsonls)
    found_tasks = []
    task_dirs = [p for p in root.iterdir() if p.is_dir()]
    for task_dir in task_dirs:
        fps_dir = task_dir / fps
        if not fps_dir.exists():
            continue
        if list(fps_dir.glob("*.jsonl")):
            found_tasks.append(task_dir.name)

    # enforce your requested order; if none match, fall back to found order
    tasks = [t for t in TASK_ORDER if t in found_tasks]
    if not tasks:
        tasks = sorted(found_tasks)

    # populate stats only for selected tasks
    for task_name in tasks:
        task_dir = root / task_name
        fps_dir = task_dir / fps
        jsonls = list(fps_dir.glob("*.jsonl"))
        for jf in jsonls:
            correct = total = 0
            for ex in load_jsonl(jf):
                pred = pick_letter(ex.get("response"))
                gt = pick_letter(ex.get("gt"))
                if pred is None or gt is None:
                    continue
                total += 1
                correct += int(pred == gt)

            stats[task_name][jf.stem][0] += correct
            stats[task_name][jf.stem][1] += total

    models = sorted({m for t in tasks for m in stats[t]})

    rows = []

    # Count row: number of QAs per task (take max across models, as you had)
    count_row = {"Models": "Count"}
    for t in tasks:
        count_row[t] = max((stats[t][m][1] for m in stats[t]), default=0)
    count_row["All"] = sum(count_row[t] for t in tasks)
    rows.append(count_row)

    # Model rows: task accuracies + weighted "All" (micro-average) across tasks
    for m in models:
        row = {"Models": f"{model_name(m)} ({fps} fps)"}
        all_correct = 0
        all_total = 0

        for t in tasks:
            c, tot = stats[t].get(m, (0, 0))
            all_correct += c
            all_total += tot
            row[t] = None if tot == 0 else round(100 * c / tot, 2)

        # Weighted average by #QAs (i.e., micro-average across tasks)
        row["All"] = None if all_total == 0 else round(100 * all_correct / all_total, 2)
        rows.append(row)

    df = pd.DataFrame(rows).set_index("Models")

    # enforce column order
    df = df[tasks + ["All"]]
    return df


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="parsed_results")
    ap.add_argument("--fps", type=int, default=2)
    args = ap.parse_args()

    df = build_df(args.root, args.fps)
    print(df)
