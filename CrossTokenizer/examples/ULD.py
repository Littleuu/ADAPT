import torch
import torch.nn.functional as F
from .various_divergence import VariousDivergence


class ULDKD(VariousDivergence):

    def __init__(self, args, padding_id=-100) -> None:
        super().__init__(args, padding_id=padding_id)
        self.kd_rate = args.kd_rate
        self.kd_temp = args.kd_temperature
        self.crossentropy_weight = getattr(args, "crossentropy_weight", 1.0)
        self.distillation_weight = getattr(args, "distillation_weight", 1.0)

    def forward(
        self,
        distiller,
        input_data,
        output_data,
        logging_output,
        batch_denom,
    ):
        student_model = distiller.student_model
        teacher_model = distiller.teacher_model

        # 1. forward
        student_outputs = student_model(
            input_data["input_ids"],
            attention_mask=input_data["attention_mask"],
            labels=output_data["label"],
        )
        with torch.no_grad():
            teacher_outputs = teacher_model(
                input_data[f"teacher_{distiller.teacher_model_type}_input_ids"],
                attention_mask=input_data[f"teacher_{distiller.teacher_model_type}_attention_mask"],
                labels=output_data[f"teacher_{distiller.teacher_model_type}_label"],
            )

        student_logits = student_outputs.logits
        teacher_logits = teacher_outputs.logits

        # 2. cross-entropy (SFT) loss
        log = {}
        ce_loss = self.compute_cross_entropy_loss(student_logits, output_data["label"], log=log)[0]

        # 3. distillation loss (L1 diff after temperature softmax)
        s_probs = F.softmax(student_logits / self.kd_temp, dim=-1)
        t_probs = F.softmax(teacher_logits / self.kd_temp, dim=-1)
        kd_loss = torch.abs(s_probs - t_probs).sum(-1).mean()

        # 4. 总 loss
        loss = self.crossentropy_weight * ce_loss + self.distillation_weight * kd_loss
        log["ce_loss"] = ce_loss
        log["kd_loss"] = kd_loss
        log["loss"] = loss

        # 5. 准确率
        accuracy = self.compute_token_accuracy(student_logits, output_data["label"])
        log["accuracy"] = accuracy

        # 6. 记录
        logging_output = self.record_logging_output(logging_output, batch_denom, log)

        return loss / batch_denom, logging_output
