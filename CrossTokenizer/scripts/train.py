import argparse
import torch
from torch.utils.data import DataLoader
from transformers import AdamW
import importlib.util

from scripts.distiller import Distiller, DistillArgs
from scripts.collator import DualTokenizerCollator


def load_dataset_module(path: str):
    """动态加载 dataset/loader 下的 py 文件"""
    spec = importlib.util.spec_from_file_location("dataset_module", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--student", required=True, help="student model name (HF repo)")
    ap.add_argument("--teacher", default=None, help="teacher model name (HF repo)")
    ap.add_argument("--method", default="sft", help="distillation method: sft/uld/mined/dskd")
    ap.add_argument("--dataset", required=True, help="path to dataset loader .py (e.g. dataset/loader/fairytaleqa.py)")
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--bs", type=int, default=2)
    ap.add_argument("--lr", type=float, default=5e-5)
    ap.add_argument("--outdir", default="runs/student-final")
    args = ap.parse_args()

    # ---- 1. init distiller ----
    dargs = DistillArgs(
        student_name=args.student,
        teacher_name=args.teacher,
        method=args.method,
        device="cuda" if torch.cuda.is_available() else "cpu"
    )
    distiller = Distiller(dargs)

    # ---- 2. dataset & dataloader ----
    dataset_module = load_dataset_module(args.dataset)
    train_ds = dataset_module.get_split(distiller.student_tokenizer, "train")
    val_ds   = dataset_module.get_split(distiller.student_tokenizer, "val")

    collator = DualTokenizerCollator(teacher_type=dargs.teacher_type)
    train_loader = DataLoader(train_ds, batch_size=args.bs, shuffle=True, collate_fn=collator)
    val_loader   = DataLoader(val_ds, batch_size=args.bs, shuffle=False, collate_fn=collator)

    # ---- 3. optimizer ----
    opt = AdamW(distiller.student_model.parameters(), lr=args.lr)

    # ---- 4. training loop ----
    for epoch in range(args.epochs):
        distiller.student_model.train()
        total_loss = 0
        for step, batch in enumerate(train_loader):
            batch = distiller.move_batch_to_device(batch, distiller.device)
            loss, _ = distiller.train_step(batch, {}, 1)
            loss.backward()
            opt.step()
            opt.zero_grad()
            total_loss += loss.item()
            if step % 10 == 0:
                print(f"Epoch {epoch} step {step}: loss={loss.item():.4f}")
        print(f"Epoch {epoch} train avg loss {total_loss/len(train_loader):.4f}")

        # ---- 5. validation ----
        distiller.student_model.eval()
        tot = 0
        with torch.no_grad():
            for batch in val_loader:
                batch = distiller.move_batch_to_device(batch, distiller.device)
                l, _ = distiller.eval_step(batch, {}, 1)
                tot += l.item()
        print(f"Epoch {epoch} val loss {tot/len(val_loader):.4f}")

    # ---- 6. save ----
    distiller.student_model.save_pretrained(args.outdir)
    distiller.student_tokenizer.save_pretrained(args.outdir)
    print(f"✅ Saved final student model to {args.outdir}")


if __name__ == "__main__":
    main()
