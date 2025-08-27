# dataset/transfer.py
from pathlib import Path
from datasets import load_dataset
import json

def convert_dialogsum(out_dir: Path):
    out_dir.mkdir(parents=True, exist_ok=True)
    ds = None
    tried = []

    # 1) 优先用大家常用的 DialogSum 数据集
    for repo in ["knkarthick/dialogsum", "Salesforce/dialogsum"]:
        try:
            ds = load_dataset(repo)  # splits: train/validation/test
            print(f"[DialogSum] loaded from {repo}")
            break
        except Exception as e:
            tried.append((repo, str(e)))

    if ds is None:
        # 2) 兜底：提示从本地加载
        raise RuntimeError(
            "Cannot load DialogSum from Hugging Face. Tried: "
            + ", ".join([r for r,_ in tried])
            + "\nIf you have a local JSON file, set DIALOGSUM_LOCAL=/path/to/dialogsum.jsonl "
              "or replace the loader below with your local path."
        )

    # 统一导出为 {instruction, input, output} 或你项目里需要的键
    def _normalize(example):
        # HuggingFace 的 knkarthick/dialogsum 字段：dialogue, summary
        dialog = example.get("dialogue") or example.get("dialog") or ""
        summ = example.get("summary") or example.get("summarization") or ""
        return {
            "instruction": "Summarize the following dialogue.",
            "input": dialog,
            "output": summ
        }

    report = {}
    for split in ["train", "validation", "test"]:
        if split not in ds:
            continue
        data = [_normalize(ex) for ex in ds[split]]
        out_fp = out_dir / f"{split}.jsonl"
        with out_fp.open("w", encoding="utf-8") as f:
            for row in data:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
        report[split] = {"count": len(data), "path": str(out_fp)}

    return report

def main():
    out_root = Path("prepared_datasets")
    out_root.mkdir(parents=True, exist_ok=True)

    report = {}
    report["dialogsum"] = convert_dialogsum(out_root / "dialogsum")

    with (out_root / "report.json").open("w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    print("Done. Report saved to", out_root / "report.json")


if __name__ == "__main__":
    main()
