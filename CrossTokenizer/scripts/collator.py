from typing import Dict, List, Any
import torch

class DualTokenizerCollator:

    def __init__(self, teacher_type: str, pad_id: int = -100):
        self.teacher_type = teacher_type
        self.pad_id = pad_id

    def __call__(self, batch: List[Dict[str, Any]]) -> Dict[str, torch.Tensor]:
        keys = [
            "input_ids", "attention_mask", "labels",
            f"teacher_{self.teacher_type}_input_ids",
            f"teacher_{self.teacher_type}_attention_mask",
            f"teacher_{self.teacher_type}_label",
        ]
        out: Dict[str, torch.Tensor] = {}
        for k in keys:
            if k in batch[0]:
                seqs = [torch.tensor(x[k]) for x in batch]
                padv = self.pad_id if k.endswith(("label","labels")) else 0
                out[k] = torch.nn.utils.rnn.pad_sequence(seqs, batch_first=True, padding_value=padv)
        if "labels" in out:
            out["label"] = out.pop("labels")
        return out
