import torch
from .various_divergence import VariousDivergence


class SFTKD(VariousDivergence):
    """
    Supervised Fine-Tuning (SFT) + Knowledge Distillation (KD).
    """

    def __init__(self, args, padding_id=-100) -> None:
        super().__init__(args, padding_id=padding_id)
        self.kd_rate = args.kd_rate
        self.kd_temp = args.kd_temperature

    def forward(
        self,
        distiller,
        input_data,
        output_data,
        logging_output,
        batch_denom,
    ):
        # 1. 学生 forward
        model = distiller.student_model
        outputs = model(
            input_data["input_ids"],
            attention_mask=input_data["attention_mask"],
            position_ids=input_data.get("position_ids", None),
            output_hidden_states=True
        )
        student_logits = outputs.logits

        # 2. 计算 SFT loss（监督交叉熵）
        log = {}
        sft_loss = self.compute_cross_entropy_loss(
            student_logits, output_data["label"], log=log
        )[0]

        # 3. 老师 forward
        teacher_model = distiller.teacher_model
        with torch.no_grad():
            teacher_model.eval()
            teacher_outputs = teacher_model(
                input_data[f"teacher_{distiller.teacher_model_type}_input_ids"],
                attention_mask=input_data[f"teacher_{distiller.teacher_model_type}_attention_mask"],
                position_ids=input_data.get(f"teacher_{distiller.teacher_model_type}_position_ids", None),
                output_hidden_states=True,
            )
        teacher_logits = teacher_outputs.logits

        # 4. KD loss（KL 蒸馏，teacher → student）
        kd_loss = self.compute_forward_kl_divergence(
            student_logits, teacher_logits, output_data["label"], log=log
        )

        # 5. 混合 loss
        loss = (1.0 - self.kd_rate) * sft_loss + self.kd_rate * kd_loss
        log["sft_loss"] = sft_loss
        log["kd_loss"] = kd_loss
        log["loss"] = loss

        # 6. 准确率
        accuracy = self.compute_token_accuracy(student_logits, output_data["label"])
        log["accuracy"] = accuracy

        # 7. 记录日志
        logging_output = self.record_logging_output(logging_output, batch_denom, log)

        return loss / batch_denom, logging_output
