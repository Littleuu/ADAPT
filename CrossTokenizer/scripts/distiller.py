# utils/distiller.py
import torch
import torch.nn as nn
import torch.distributed as dist
from typing import Dict, Any, Optional, Tuple
from transformers import AutoModelForCausalLM, AutoTokenizer

# ===== 导入你的 KD 方法（按需存在即可） =====
try:
    from examples.ULD import ULDKD
except Exception:
    ULDKD = None
try:
    from examples.MinED import MinEditDisForwardKLD
except Exception:
    MinEditDisForwardKLD = None
try:
    from examples.DSKD import DualSpaceKD
except Exception:
    DualSpaceKD = None
try:
    from examples.SFT import SFTKD
except Exception:
    SFTKD = None


class DistillArgs:
    """
    最小必要参数 + 合理默认，避免你在方法里 getattr 报缺字段。
    """
    def __init__(
        self,
        student_name: str,
        teacher_name: Optional[str] = None,
        method: str = "sft",
        device: str = "cuda",
        # 默认即可
        teacher_type: str = "llama",
        pure_bf16: bool = False,
        fp16: bool = False,
        # CE / KD 常用超参（Many of your classes read these）
        label_smoothing: float = 0.0,
        kd_rate: float = 1.0,
        kd_temperature: float = 1.0,
        teacher_temperature: float = 1.0,
        kd_objective: str = "forward_kl",
        adaptive_kl_alpha: float = 0.5,
        skew_lambda: float = 0.5,
        model_type: str = "",
        report_logits: bool = False,
        # ULD 里会读取
        crossentropy_weight: float = 1.0,
        distillation_weight: float = 1.0,
    ):
        self.student_name = student_name
        self.teacher_name = teacher_name
        self.method = method
        self.device = device

        self.teacher_type = teacher_type
        self.pure_bf16 = pure_bf16
        self.fp16 = fp16

        self.label_smoothing = label_smoothing
        self.kd_rate = kd_rate
        self.kd_temperature = kd_temperature
        self.teacher_temperature = teacher_temperature
        self.kd_objective = kd_objective
        self.adaptive_kl_alpha = adaptive_kl_alpha
        self.skew_lambda = skew_lambda
        self.model_type = model_type
        self.report_logits = report_logits

        self.crossentropy_weight = crossentropy_weight
        self.distillation_weight = distillation_weight


class Distiller:
    """
    - 持有 student/teacher 与各自 tokenizer
    - 构建 teacher→student 词表映射（MinED 用）
    - （可选）构建隐藏态投影器（DSKD 用）
    - 提供 train_step / eval_step，按你的 forward 签名调用
    批数据约定（collator 需按此产出）：
      学生：input_ids / attention_mask / (position_ids) / label
      教师：teacher_{teacher_type}_input_ids / _attention_mask / (_position_ids) / teacher_{teacher_type}_label
    """

    def __init__(self, args: DistillArgs):
        self.args = args
        self.device = torch.device(args.device if torch.cuda.is_available() else "cpu")

        # 学生
        self.student_model = AutoModelForCausalLM.from_pretrained(args.student_name)
        self.student_model.to(self.device)
        self.student_tokenizer = AutoTokenizer.from_pretrained(args.student_name, use_fast=True)

        # 教师（可选）
        self.teacher_model = None
        self.teacher_tokenizers: Dict[str, Any] = {}
        if args.teacher_name:
            self.teacher_model = AutoModelForCausalLM.from_pretrained(args.teacher_name)
            self.teacher_model.to(self.device)
            self.teacher_tokenizers[args.teacher_type] = AutoTokenizer.from_pretrained(
                args.teacher_name, use_fast=True
            )

        # 有的实现用到了 distiller.teacher_model_type
        self.teacher_model_type = args.teacher_type

        # autocast 精度
        self.autocast_dtype = torch.bfloat16 if args.pure_bf16 else (torch.float16 if args.fp16 else None)

        # === 词表映射（teacher→student），MinED 需要 ===
        self.tea2stu_id_mapping = None
        self.stu2tea_id_mapping_stu = None
        self.stu2tea_id_mapping_tea = None
        if self.teacher_model is not None:
            (
                self.tea2stu_id_mapping,
                self.stu2tea_id_mapping_stu,
                self.stu2tea_id_mapping_tea,
            ) = build_vocab_maps(self.student_tokenizer, self.teacher_tokenizers[args.teacher_type], self.device)

        # === （可选）隐藏态投影器（DSKD） ===
        self.projectors = build_projectors(self.student_model, self.teacher_model)

        # 选择方法
        self.method = build_method(args.method, args)

        # fp16 scaler（bf16 不需要）
        self.scaler = torch.cuda.amp.GradScaler(enabled=bool(args.fp16))

    # ---------- core ----------
    def train_step(self, batch: Dict[str, torch.Tensor], logging_output: Dict[str, Any], batch_denom: int):
        input_data, output_data = self._split_batch(batch)
        ctx = torch.autocast(self.device.type, dtype=self.autocast_dtype, enabled=self.autocast_dtype is not None)
        with ctx:
            loss, logging_output = self.method.forward(self, input_data, output_data, logging_output, batch_denom)
        return loss, logging_output

    @torch.no_grad()
    def eval_step(self, batch: Dict[str, torch.Tensor], logging_output: Dict[str, Any], batch_denom: int):
        self.student_model.eval()
        if self.teacher_model is not None:
            self.teacher_model.eval()
        input_data, output_data = self._split_batch(batch)
        ctx = torch.autocast(self.device.type, dtype=self.autocast_dtype, enabled=self.autocast_dtype is not None)
        with ctx:
            loss, logging_output = self.method.forward(self, input_data, output_data, logging_output, batch_denom)
        return loss, logging_output

    # ---------- utils ----------
    def maybe_ddp_allreduce_scalar(self, tensor: torch.Tensor):
        if dist.is_available() and dist.is_initialized():
            dist.all_reduce(tensor, op=dist.ReduceOp.SUM)
            tensor /= dist.get_world_size()
        return tensor

    @staticmethod
    def move_batch_to_device(batch: Dict[str, torch.Tensor], device: torch.device) -> Dict[str, torch.Tensor]:
        for k, v in list(batch.items()):
            if isinstance(v, torch.Tensor):
                batch[k] = v.to(device, non_blocking=True)
        return batch

    def _split_batch(self, batch: Dict[str, torch.Tensor]):
        # 学生侧
        input_keys = ["input_ids", "attention_mask", "position_ids"]
        input_data = {k: batch[k] for k in input_keys if k in batch}
        output_data = {"label": batch.get("label")}

        # 教师侧（按 teacher_type 拼后缀）
        ttype = self.args.teacher_type
        for k in [f"teacher_{ttype}_input_ids", f"teacher_{ttype}_attention_mask", f"teacher_{ttype}_position_ids"]:
            if k in batch:
                input_data[k] = batch[k]
        if f"teacher_{ttype}_label" in batch:
            output_data[f"teacher_{ttype}_label"] = batch[f"teacher_{ttype}_label"]

        return input_data, output_data


# ===== helpers =====
def build_method(name: str, args: DistillArgs):
    name = (name or "").lower()
    if name in ["uld", "uld_kd", "uldloss"] and ULDKD is not None:
        return ULDKD(args)
    if name in ["mined", "mined_fkld", "min_edit_dis_fkld"] and MinEditDisForwardKLD is not None:
        return MinEditDisForwardKLD(args)
    if name in ["dskd", "dualspace"] and DualSpaceKD is not None:
        return DualSpaceKD(args)
    if SFTKD is not None:
        return SFTKD(args)
    raise ValueError(f"KD method '{name}' not available and SFTKD not found.")


def build_vocab_maps(stu_tok, tea_tok, device) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    teacher→student 词表硬匹配（字符串相等 + 去常见前缀 '▁' / 'Ġ' 兜底）。
    返回：
      tea2stu_id_mapping: [|V_t|]（若无匹配则为 -1）
      stu2tea_id_mapping_stu: [M]（匹配到的 student ids）
      stu2tea_id_mapping_tea: [M]（与上面对齐的 teacher ids）
    """
    t_vocab = tea_tok.get_vocab()
    s_vocab = stu_tok.get_vocab()

    # id->token
    t_id2tok = [None] * len(t_vocab)
    for tok, idx in t_vocab.items():
        if idx < len(t_id2tok):
            t_id2tok[idx] = tok

    tea2stu = torch.full((len(t_vocab),), -1, dtype=torch.long)
    pairs_s, pairs_t = [], []

    for t_id, t_tok in enumerate(t_id2tok):
        if t_tok is None:
            continue
        for c in (t_tok, t_tok.lstrip("▁"), t_tok.lstrip("Ġ")):
            if c in s_vocab:
                s_id = s_vocab[c]
                tea2stu[t_id] = s_id
                pairs_s.append(s_id)
                pairs_t.append(t_id)
                break

    stu_ids = torch.tensor(pairs_s, dtype=torch.long)
    tea_ids = torch.tensor(pairs_t, dtype=torch.long)
    return tea2stu.to(device), stu_ids.to(device), tea_ids.to(device)


def build_projectors(student_model: nn.Module, teacher_model: Optional[nn.Module]):
    """
    DSKD 用线性投影器；若隐藏维一致或 teacher 不存在，则返回 Identity。
    """
    proj = {"t2s": nn.Identity(), "s2t": nn.Identity()}
    if teacher_model is None:
        return proj
    try:
        s_dim = student_model.get_input_embeddings().embedding_dim
        t_dim = teacher_model.get_input_embeddings().embedding_dim
        if s_dim != t_dim:
            proj["t2s"] = nn.Linear(t_dim, s_dim, bias=False)
            proj["s2t"] = nn.Linear(s_dim, t_dim, bias=False)
    except Exception:
        pass
    return proj
