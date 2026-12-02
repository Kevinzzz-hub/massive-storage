"""Evaluate the official local-model mode: generate through the running /query server, then grade.

generate: POSTs each question (sample_id + question only) to the query server and stores
          answers/<sample_id>.json. Resumable; references are never opened in this phase.
grade:    after all answers exist, scores them with the unchanged RELAXED_PROMPT judge in
          batches of 10, exactly like scripts/evaluate_competition_188.py, through the
          budgeted cloud client and the existing private ledger.
"""
import argparse, hashlib, importlib.util, json, sys, time, urllib.request
from pathlib import Path


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=1), encoding="utf-8")
    tmp.replace(path)


def generate(args):
    questions = json.loads(Path(args.questions).read_text(encoding="utf-8"))
    if any(set(row) != {"sample_id", "question"} for row in questions):
        raise ValueError("Generation accepts only sample_id and question.")
    answers = Path(args.output) / "answers"
    for number, row in enumerate(questions, 1):
        target = answers / f"{row['sample_id']}.json"
        if target.exists() and json.loads(target.read_text(encoding="utf-8")).get("answer"):
            continue
        started = time.monotonic()
        body = json.dumps({"question": row["question"]}).encode()
        request = urllib.request.Request(args.url, data=body, headers={"Content-Type": "application/json"})
        record = {"sample_id": row["sample_id"], "question": row["question"]}
        try:
            with urllib.request.urlopen(request, timeout=args.timeout) as response:
                record["answer"] = json.load(response)["answer"]
        except Exception as error:  # keep going; the failure is recorded and retried next run
            detail = ""
            if hasattr(error, "read"):
                try:
                    detail = error.read(600).decode("utf-8", "replace")
                except Exception:
                    pass
            record.update(answer="", error=f"{type(error).__name__}: {error} {detail}"[:800])
        record["elapsed_s"] = round(time.monotonic() - started, 3)
        write(target, record)
        print(f"[{number}/{len(questions)}] {row['sample_id']} {record['elapsed_s']}s"
              + (" ERROR " + record["error"][:160] if record.get("error") else ""), flush=True)


def grade(args):
    root = Path(args.source_root)
    evaluator = load(root / "scripts/evaluate_competition_188.py", "evaluator_for_local_grading")
    sys.path.insert(0, str(root))
    from scripts import bailian_api as api
    from local_services import cloud_generation as cloud
    state = Path(args.state_dir)
    api.STATE_DIR = state
    api.CREDENTIALS = state / "credentials.json"
    ledger = json.loads((state / "shared_budget.json").read_text())
    if ledger["limit_micro_rmb"] != args.limit_micro_rmb:
        raise ValueError("Explicit cap must equal the existing ledger cap.")
    cloud.AUTHORIZED_LIMIT_MICRO_RMB = args.limit_micro_rmb

    questions = json.loads(Path(args.questions).read_text(encoding="utf-8"))
    output = Path(args.output)
    rows = []
    for row in questions:
        answer = json.loads((output / "answers" / f"{row['sample_id']}.json").read_text(encoding="utf-8"))
        if not answer.get("answer"):
            raise ValueError("Missing answer for " + row["sample_id"] + "; run generate again first.")
        rows.append(answer)
    references = evaluator.load_references(args.references, questions)  # opened only now
    rows = [{"sample_id": r["sample_id"], "question": r["question"],
             "ground_truth": references[r["sample_id"]]["answer"], "prediction": r["answer"]} for r in rows]
    prompt = evaluator.judge_prompt(root)
    previous, cloud.SYSTEM = cloud.SYSTEM, prompt
    graded, ids = [], []
    try:
        client = cloud.CloudGeneration(state_dir=state, output_cap=4096)
        client.records_dir = output / "cloud_calls"
        for start in range(0, len(rows), 10):
            batch = rows[start:start + 10]
            path = output / "scores_batches" / f"batch_{start // 10 + 1:02d}.json"
            user = (f"Evaluate each item independently using the unchanged evaluation rules. Return a JSON array of exactly {len(batch)} objects, each with sample_id, score (0 or 1), and a brief reason. Do not skip or duplicate items. Input data follows:\n"
                    + json.dumps(batch, ensure_ascii=False))
            digest = hashlib.sha256((prompt + "\n" + user).encode()).hexdigest()
            expected = {row["sample_id"] for row in batch}
            part = json.loads(path.read_text(encoding="utf-8")) if path.exists() else None
            if not part or part.get("input_sha256") != digest:
                for attempt in range(3):
                    raw = client.complete([{"role": "user", "content": user}])
                    try:
                        scores = evaluator.parse_scores(raw, expected)
                        break
                    except Exception:
                        if attempt == 2:
                            raise
                part = {"input_sha256": digest, "rows": scores, "cloud_call_id": client.last_record["id"]}
                write(path, part)
            graded.extend(part["rows"])
            ids.append(part["cloud_call_id"])
    finally:
        cloud.SYSTEM = previous
    elapsed = [json.loads((output / "answers" / f"{r['sample_id']}.json").read_text())["elapsed_s"] for r in rows]
    result = {"correct": sum(r["score"] for r in graded), "total": len(rows), "rows": graded,
              "judge_prompt": "RELAXED_PROMPT unchanged", "judge_prompt_sha256": hashlib.sha256(prompt.encode()).hexdigest(),
              "generation": "local official-mode /query server", "sum_elapsed_s": round(sum(elapsed), 1),
              "cloud_call_ids": ids}
    write(output / "scores.json", result)
    print(f"SCORE {result['correct']}/{result['total']}  sum_elapsed {result['sum_elapsed_s']}s")
    for r in graded:
        print(r["score"], r["sample_id"], "|", r["reason"][:200])


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("phase", choices=("generate", "grade"))
    p.add_argument("--questions", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--url", default="http://127.0.0.1:8081/query")
    p.add_argument("--timeout", type=int, default=900)
    p.add_argument("--references")
    p.add_argument("--source-root")
    p.add_argument("--state-dir")
    p.add_argument("--limit-micro-rmb", type=int)
    args = p.parse_args()
    generate(args) if args.phase == "generate" else grade(args)


if __name__ == "__main__":
    main()
