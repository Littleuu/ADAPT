import json
from torch.utils.data import Dataset
from transformers import PreTrainedTokenizerBase

class PubMedQADataset(Dataset):
    def __init__(self, tokenizer: PreTrainedTokenizerBase, split: str, max_len=512):
        path = f"./data/pubmedqa/{split}.jsonl"
        with open(path, "r", encoding="utf-8") as f:
            self.items = [json.loads(l) for l in f]
        self.tok = tokenizer
        self.max_len = max_len

    def __len__(self):
        return len(self.items)

    def __getitem__(self, idx):
        ex = self.items[idx]
        # 假设: {"context": "...", "question": "...", "answer": "..."}
        prompt = ex["context"].strip() + "\nQ: " + ex["question"].strip() + "\nA:"
        resp   = ex["answer"].strip()

        enc_in  = self.tok(prompt, truncation=True, max_length=self.max_len)
        enc_out = self.tok(prompt + " " + resp, truncation=True, max_length=self.max_len)

        plen = len(enc_in["input_ids"])
        labels = [-100] * plen + enc_out["input_ids"][plen:]

        return {
            "input_ids": enc_out["input_ids"],
            "attention_mask": enc_out["attention_mask"],
            "labels": labels,
            "reference": resp,   # 用于 BERTScore
        }

def get_split(dataset_config, tokenizer, split: str):
    return PubMedQADataset(tokenizer, split)
