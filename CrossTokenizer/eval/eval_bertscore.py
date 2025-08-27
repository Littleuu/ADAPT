import argparse, json, os
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from bert_score import score as bertscore


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--data", required=True, help="jsonl with fields: prompt, reference")
    ap.add_argument("--max_len", type=int, default=1024)
    ap.add_argument("--gen_len", type=int, default=128)
    args = ap.parse_args()

    tok = AutoTokenizer.from_pretrained(args.model, use_fast=True)
    model = AutoModelForCausalLM.from_pretrained(args.model).eval().cuda()

    hyps=[]; refs=[]
    with open(args.data, 'r', encoding='utf-8') as f:
        for line in f:
            ex = json.loads(line)
            p = ex['prompt']
            ipt = tok(p, return_tensors='pt', truncation=True, max_length=args.max_len).to(model.device)
            out = model.generate(**ipt, max_new_tokens=args.gen_len, do_sample=False, pad_token_id=tok.eos_token_id)
            gen = tok.decode(out[0][ipt['input_ids'].shape[1]:], skip_special_tokens=True)
            hyps.append(gen)
            refs.append(ex['reference'])
    P,R,F1 = bertscore(hyps, refs, lang='en', verbose=True)
    print({"BERTScore_P": float(P.mean()), "BERTScore_R": float(R.mean()), "BERTScore_F1": float(F1.mean())})


if __name__ == '__main__':
    main()