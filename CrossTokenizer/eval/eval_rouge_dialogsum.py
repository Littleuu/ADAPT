import argparse, json, os
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from rouge_score import rouge_scorer

@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--data", required=True, help="jsonl with fields: dialogue, summary")
    ap.add_argument("--max_len", type=int, default=2048)
    ap.add_argument("--gen_len", type=int, default=256)
    args = ap.parse_args()

    tok = AutoTokenizer.from_pretrained(args.model, use_fast=True)
    model = AutoModelForCausalLM.from_pretrained(args.model).eval().cuda()
    scorer = rouge_scorer.RougeScorer(['rougeLsum'], use_stemmer=True)

    def prompt(d):
        return f"Summarize the dialogue.\nDialogue: {d}\nSummary:"

    Rsum = 0.0; n=0
    with open(args.data, 'r', encoding='utf-8') as f:
        for line in f:
            ex = json.loads(line)
            p = prompt(ex['dialogue'])
            ipt = tok(p, return_tensors='pt', truncation=True, max_length=args.max_len).to(model.device)
            out = model.generate(**ipt, max_new_tokens=args.gen_len, do_sample=False, pad_token_id=tok.eos_token_id)
            gen = tok.decode(out[0][ipt['input_ids'].shape[1]:], skip_special_tokens=True)
            scores = scorer.score(ex['summary'], gen)
            Rsum += scores['rougeLsum'].fmeasure
            n += 1
    print(json.dumps({"count": n, "ROUGE_Lsum": Rsum/max(1,n)}, indent=2))


if __name__ == '__main__':
    main()