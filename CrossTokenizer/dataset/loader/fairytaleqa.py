import json
from torch.utils.data import Dataset
from transformers import PreTrainedTokenizerBase

class FairytaleQADataset(Dataset):
    def __init__(self, tokenizer: PreTrainedTokenizerBase, split: str, max_len=512):
        path = f"./data/fairytaleqa/{split}.jsonl"
        with open(path) as f:
            self.items = [json.loads(l) for l in f]
        self.tok = tokenizer
        self.max_len = max_len

    def __len__(self): return len(self.items)
    def __getitem__(self, idx):
        ex = self.items[idx]
        # ex: {"story": "...", "question": "...", "answer": "..."}
        prompt = ex["story"] + "\nQ: " + ex["question"] + "\nA:"
        resp   = ex["answer"]
        enc_in  = self.tok(prompt, truncation=True, max_length=self.max_len)
        enc_out = self.tok(prompt + resp, truncation=True, max_length=self.max_len)
        plen = len(enc_in["input_ids"])
        labels = [-100]*plen + enc_out["input_ids"][plen:]
        return {"input_ids": enc_out["input_ids"], "attention_mask": enc_out["attention_mask"], "labels": labels, "reference": resp}

def get_split(dataset_config, tokenizer, split: str):
    return FairytaleQADataset(tokenizer, split)
