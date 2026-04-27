"""Convert the CRAG repo's plain-text data files into this project's JSONL format."""
from __future__ import annotations

import argparse
import json
from collections import OrderedDict
from pathlib import Path
from typing import Dict, List


ROOT = Path(__file__).resolve().parents[1]


def parse_answer_list(value) -> List[str]:
    if value is None:
        return []
    if isinstance(value, list):
        return [str(v) for v in value if v is not None]
    if isinstance(value, str):
        try:
            decoded = json.loads(value)
            if isinstance(decoded, list):
                return [str(v) for v in decoded if v is not None]
        except json.JSONDecodeError:
            pass
        return [value]
    return [str(value)]


def load_popqa_answer_map(popqa_jsonl: Path) -> Dict[str, List[str]]:
    answer_map: Dict[str, List[str]] = {}
    if not popqa_jsonl.exists():
        return answer_map

    with popqa_jsonl.open("r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            item = json.loads(line)
            question = item.get("question")
            if not question:
                continue
            answers = parse_answer_list(item.get("possible_answers") or item.get("answers") or item.get("obj"))
            if item.get("obj") and str(item["obj"]) not in answers:
                answers.insert(0, str(item["obj"]))
            answer_map[question] = answers
    return answer_map


def convert_popqa(crag_root: Path) -> Path:
    test_path = crag_root / "data" / "popqa" / "test_popqa.txt"
    sources_path = crag_root / "data" / "popqa" / "sources"
    if not test_path.exists():
        raise FileNotFoundError(f"Missing CRAG PopQA file: {test_path}")

    answer_map = load_popqa_answer_map(ROOT / "data" / "popqa" / "popqa_test.jsonl")
    source_list: List[str] = []
    source_questions = set()
    if sources_path.exists():
        source_list = [line.strip() for line in sources_path.read_text(encoding="utf-8").splitlines() if line.strip()]
        source_questions = set(source_list)
    grouped: "OrderedDict[str, List[dict]]" = OrderedDict()
    current_passage = None
    continuation_lines = 0
    skipped_lines = 0

    with test_path.open("r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue
            if " [SEP] " not in line:
                if current_passage is not None:
                    current_passage["text"] = f"{current_passage['text']} {line}".strip()
                    continuation_lines += 1
                else:
                    skipped_lines += 1
                continue
            question, passage = line.split(" [SEP] ", 1)
            if source_questions and question not in source_questions:
                if current_passage is not None:
                    current_passage["text"] = f"{current_passage['text']} {line}".strip()
                    continuation_lines += 1
                else:
                    skipped_lines += 1
                continue
            passages = grouped.setdefault(question, [])
            current_passage = {
                "id": len(passages),
                "title": "",
                "text": passage.strip(),
                "score": 1.0,
            }
            passages.append(current_passage)

    out_path = ROOT / "data" / "popqa" / "popqa_longtail_w_gs.jsonl"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    output_questions = source_list if source_list else list(grouped.keys())
    with out_path.open("w", encoding="utf-8") as f:
        for question in output_questions:
            ctxs = grouped.get(question, [])
            row = {
                "question": question,
                "answers": answer_map.get(question, []),
                "ctxs": ctxs[:10],
            }
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    missing_answers = sum(1 for q in output_questions if not answer_map.get(q))
    print(f"Wrote {len(output_questions)} PopQA examples to {out_path}")
    print(f"Unique questions with parsed passages: {len(grouped)}")
    print(f"Examples without answer match: {missing_answers}")
    print(f"Continuation lines folded into passages: {continuation_lines}")
    if skipped_lines:
        print(f"Skipped orphan malformed lines: {skipped_lines}")
    return out_path


def convert_pubqa_contexts(crag_root: Path) -> Path:
    sources_path = crag_root / "data" / "pubqa" / "sources"
    retrieved_path = crag_root / "data" / "pubqa" / "retrieved_psgs"
    if not sources_path.exists() or not retrieved_path.exists():
        raise FileNotFoundError("Missing CRAG PubQA sources/retrieved_psgs files.")

    questions = sources_path.read_text(encoding="utf-8").splitlines()
    retrieved_lines = retrieved_path.read_text(encoding="utf-8").splitlines()
    out_path = ROOT / "data" / "pubhealth" / "health_claims_processed.jsonl"
    out_path.parent.mkdir(parents=True, exist_ok=True)

    with out_path.open("w", encoding="utf-8") as f:
        for i, (question, retrieved) in enumerate(zip(questions, retrieved_lines)):
            ctxs = []
            for j, passage in enumerate(retrieved.split(" [sep] ")[:10]):
                title = ""
                text = passage
                if " // " in passage:
                    title, text = passage.split(" // ", 1)
                ctxs.append({"id": j, "title": title.strip(), "text": text.strip(), "score": 1.0})
            f.write(json.dumps({"question": question, "answers": [], "ctxs": ctxs}, ensure_ascii=False) + "\n")

    print(f"Wrote {min(len(questions), len(retrieved_lines))} PubQA-context examples to {out_path}")
    print("NOTE: PubQA conversion has contexts but no gold labels unless you provide the original eval_data.")
    return out_path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--crag-root", default="/tmp/CRAG")
    parser.add_argument("--include-pubqa", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    crag_root = Path(args.crag_root)
    convert_popqa(crag_root)
    if args.include_pubqa:
        convert_pubqa_contexts(crag_root)


if __name__ == "__main__":
    main()
