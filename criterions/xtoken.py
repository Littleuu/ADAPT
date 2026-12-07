import os
from typing import Dict, List, Tuple

import torch
import torch.nn.functional as F

from .cross_entropy_loss import CrossEntropyLoss
from .sedi import align_tokenizers, merge_alignments_simple


SPARSE_PROJECTION_CACHE: Dict[Tuple, torch.Tensor] = {}
COMMON_TOKEN_MAP_CACHE: Dict[Tuple, Dict[str, torch.Tensor]] = {}


class Fp32SparseMM(torch.autograd.Function):
    @staticmethod
    @torch.cuda.amp.custom_fwd(cast_inputs=torch.float32)
    def forward(ctx, projection_matrix, dense):
        ctx.projection_matrix = projection_matrix
        return torch.sparse.mm(projection_matrix.transpose(0, 1), dense)

    @staticmethod
    @torch.cuda.amp.custom_bwd
    def backward(ctx, grad_output):
        grad_dense = torch.sparse.mm(ctx.projection_matrix, grad_output)
        return None, grad_dense


def loadProjectionFile(path):
    return torch.load(path, map_location="cpu", weights_only=False)


def loadSparseProjectionMatrix(path, device, student_vocab_size, teacher_vocab_size):
    cache_key = (
        os.path.abspath(path),
        str(device),
        int(student_vocab_size),
        int(teacher_vocab_size),
    )

    if cache_key in SPARSE_PROJECTION_CACHE:
        return SPARSE_PROJECTION_CACHE[cache_key]

    data = loadProjectionFile(path)
    top_indices = data["indices"].long()
    top_likelihoods = data["likelihoods"].float()

    usable_vocab_size = min(top_indices.shape[0], student_vocab_size)
    top_indices = top_indices[:usable_vocab_size]
    top_likelihoods = top_likelihoods[:usable_vocab_size]

    top_k = top_indices.shape[1]
    rows = torch.arange(usable_vocab_size).unsqueeze(1).expand(-1, top_k).reshape(-1)
    columns = top_indices.reshape(-1)
    values = top_likelihoods.reshape(-1)

    valid = (
        (columns >= 0)
        & (columns < teacher_vocab_size)
        & torch.isfinite(values)
        & (values > 0)
    )

    sparse_indices = torch.stack([rows[valid], columns[valid]], dim=0)
    projection_matrix = torch.sparse_coo_tensor(
        sparse_indices,
        values[valid],
        size=(student_vocab_size, teacher_vocab_size),
        dtype=torch.float32,
        device=device,
    ).coalesce()

    SPARSE_PROJECTION_CACHE[cache_key] = projection_matrix
    return projection_matrix


def loadCommonTokenMap(
    path,
    device,
    student_vocab_size,
    teacher_vocab_size,
    threshold=0.0,
):
    cache_key = (
        os.path.abspath(path),
        str(device),
        int(student_vocab_size),
        int(teacher_vocab_size),
        float(threshold),
    )

    if cache_key in COMMON_TOKEN_MAP_CACHE:
        return COMMON_TOKEN_MAP_CACHE[cache_key]

    data = loadProjectionFile(path)
    top_indices = data["indices"].long().to(device)
    top_likelihoods = data["likelihoods"].float().to(device)

    usable_vocab_size = min(top_indices.shape[0], student_vocab_size)
    top_indices = top_indices[:usable_vocab_size]
    top_likelihoods = top_likelihoods[:usable_vocab_size]

    max_weights, max_positions = top_likelihoods.max(dim=-1)
    student_candidates = torch.where(max_weights > threshold)[0]

    teacher_candidates = top_indices[
        student_candidates,
        max_positions[student_candidates],
    ]
    candidate_weights = max_weights[student_candidates]

    valid = (
        (teacher_candidates >= 0)
        & (teacher_candidates < teacher_vocab_size)
        & torch.isfinite(candidate_weights)
    )

    student_candidates = student_candidates[valid]
    teacher_candidates = teacher_candidates[valid]
    candidate_weights = candidate_weights[valid]

    max_weight_per_teacher = torch.full(
        (teacher_vocab_size,),
        float("-inf"),
        dtype=candidate_weights.dtype,
        device=device,
    )
    max_weight_per_teacher.scatter_reduce_(
        0,
        teacher_candidates,
        candidate_weights,
        reduce="amax",
        include_self=True,
    )

    is_max_weight = candidate_weights >= max_weight_per_teacher[teacher_candidates]
    sentinel = student_vocab_size

    eligible_student_ids = torch.where(
        is_max_weight,
        student_candidates,
        torch.full_like(student_candidates, sentinel),
    )

    min_student_per_teacher = torch.full(
        (teacher_vocab_size,),
        sentinel,
        dtype=torch.long,
        device=device,
    )
    min_student_per_teacher.scatter_reduce_(
        0,
        teacher_candidates,
        eligible_student_ids,
        reduce="amin",
        include_self=True,
    )

    winner_mask = (
        is_max_weight
        & (student_candidates == min_student_per_teacher[teacher_candidates])
    )

    common_student = student_candidates[winner_mask]
    common_teacher = teacher_candidates[winner_mask]

    sort_order = torch.argsort(common_student)
    common_student = common_student[sort_order]
    common_teacher = common_teacher[sort_order]

    student_common_mask = torch.zeros(
        student_vocab_size,
        dtype=torch.bool,
        device=device,
    )
    teacher_common_mask = torch.zeros(
        teacher_vocab_size,
        dtype=torch.bool,
        device=device,
    )

    student_common_mask[common_student] = True
    teacher_common_mask[common_teacher] = True

    result = {
        "common_student": common_student,
        "common_teacher": common_teacher,
        "uncommon_student": torch.where(~student_common_mask)[0],
        "uncommon_teacher": torch.where(~teacher_common_mask)[0],
    }

    COMMON_TOKEN_MAP_CACHE[cache_key] = result
    return result


class XTokenDistillation(CrossEntropyLoss):
    def __init__(self, args):
        super().__init__(args)

        self.args = args
        self.kd_rate = args.kd_rate
        self.temperature = args.xtoken_temperature
        self.loss_type = args.xtoken_loss_type
        self.projection_path = args.xtoken_projection_matrix_path
        self.vocab_topk = args.xtoken_vocab_topk or 8192
        self.uncommon_topk = args.xtoken_uncommon_topk
        self.common_threshold = args.xtoken_common_threshold
        self.common_kl_weight = getattr(args, "xtoken_common_kl_weight", 1.0)
        self.uncommon_l1_weight = getattr(args, "xtoken_uncommon_l1_weight", 1.0)

    @staticmethod
    def chainRuleMerge(log_probabilities, groups):
        chunks = []
        for group in groups:
            group = [i for i in group if i < log_probabilities.shape[0]]
            merged = log_probabilities[group].sum(dim=0)
            chunks.append(merged - torch.logsumexp(merged, dim=-1))
        return torch.stack(chunks, dim=0)

    @staticmethod
    def preparePairedGroups(alignment, student_length, teacher_length):
        paired_groups = []

        for student_group, teacher_group in alignment:
            student_group = [i for i in student_group if i < student_length]
            teacher_group = [i for i in teacher_group if i < teacher_length]

            if student_group and teacher_group:
                paired_groups.append((student_group, teacher_group))

        return paired_groups

    def computePKL(
        self,
        student_logits,
        teacher_logits,
        paired_groups,
        projection_matrix,
    ):
        temperature = self.temperature
        eps = 1e-10

        student_groups = [group[0] for group in paired_groups]
        teacher_groups = [group[1] for group in paired_groups]

        student_log_probs = F.log_softmax(
            student_logits.float() / temperature,
            dim=-1,
        )
        teacher_log_probs = F.log_softmax(
            teacher_logits.float() / temperature,
            dim=-1,
        )

        student_chunks = self.chainRuleMerge(student_log_probs, student_groups)
        teacher_chunks = self.chainRuleMerge(teacher_log_probs, teacher_groups)

        projected_student = Fp32SparseMM.apply(
            projection_matrix,
            student_chunks.exp().transpose(0, 1),
        ).transpose(0, 1)

        projected_student = projected_student / (
            projected_student.sum(dim=-1, keepdim=True) + eps
        )

        if self.vocab_topk > 0:
            top_k = min(self.vocab_topk, teacher_chunks.shape[-1])

            with torch.no_grad():
                importance = teacher_chunks.max(dim=0).values
                top_indices = torch.topk(importance, k=top_k).indices

            projected_student = projected_student[:, top_indices]
            teacher_probs = teacher_chunks[:, top_indices].exp()
        else:
            teacher_probs = teacher_chunks.exp()

        projected_student = projected_student / (
            projected_student.sum(dim=-1, keepdim=True) + eps
        )
        teacher_probs = teacher_probs / (
            teacher_probs.sum(dim=-1, keepdim=True) + eps
        )

        student_log_projected = (projected_student + eps).log()
        teacher_log_selected = (teacher_probs + eps).log()

        pkl = F.kl_div(
            student_log_projected,
            teacher_log_selected,
            reduction="none",
            log_target=True,
        ).sum(dim=-1)

        return pkl.mean() * temperature**2

    def computeHKL(
        self,
        student_logits,
        teacher_logits,
        paired_groups,
        token_map,
    ):
        temperature = self.temperature

        student_groups = [group[0] for group in paired_groups]
        teacher_groups = [group[1] for group in paired_groups]

        student_log_probs = F.log_softmax(
            student_logits.float() / temperature,
            dim=-1,
        )
        teacher_log_probs = F.log_softmax(
            teacher_logits.float() / temperature,
            dim=-1,
        )

        student_chunks = self.chainRuleMerge(student_log_probs, student_groups)
        teacher_chunks = self.chainRuleMerge(teacher_log_probs, teacher_groups)

        common_student = token_map["common_student"]
        common_teacher = token_map["common_teacher"]
        uncommon_student = token_map["uncommon_student"]
        uncommon_teacher = token_map["uncommon_teacher"]

        if common_student.numel() > 0:
            common_kl = F.kl_div(
                student_chunks[:, common_student],
                teacher_chunks[:, common_teacher],
                reduction="none",
                log_target=True,
            ).sum(dim=-1).mean()
        else:
            common_kl = student_chunks.new_zeros(())

        if uncommon_student.numel() > 0 and uncommon_teacher.numel() > 0:
            student_uncommon = student_chunks[:, uncommon_student].exp()
            teacher_uncommon = teacher_chunks[:, uncommon_teacher].exp()

            student_uncommon = student_uncommon.sort(
                dim=-1,
                descending=True,
            ).values
            teacher_uncommon = teacher_uncommon.sort(
                dim=-1,
                descending=True,
            ).values

            if self.uncommon_topk > 0:
                top_k = min(
                    self.uncommon_topk,
                    student_uncommon.shape[-1],
                    teacher_uncommon.shape[-1],
                )
                student_uncommon = student_uncommon[:, :top_k]
                teacher_uncommon = teacher_uncommon[:, :top_k]

            compare_length = min(
                student_uncommon.shape[-1],
                teacher_uncommon.shape[-1],
            )

            uncommon_l1 = F.l1_loss(
                student_uncommon[:, :compare_length],
                teacher_uncommon[:, :compare_length],
                reduction="none",
            ).sum(dim=-1).mean()
        else:
            uncommon_l1 = student_chunks.new_zeros(())

        return (
            self.common_kl_weight * common_kl
            + self.uncommon_l1_weight * uncommon_l1
        ) * temperature**2

    def computeSampleKD(
        self,
        student_logits,
        teacher_logits,
        student_ids,
        teacher_ids,
        student_tokenizer,
        teacher_tokenizer,
        projection_matrix,
        token_map,
    ):
        student_text = student_tokenizer.decode(
            student_ids[1:],
            skip_special_tokens=True,
        )
        teacher_text = teacher_tokenizer.decode(
            teacher_ids[1:],
            skip_special_tokens=True,
        )

        text_length = min(len(student_text), len(teacher_text))
        alignment_text = student_text[:text_length]

        alignment, _, _ = align_tokenizers(
            alignment_text,
            student_tokenizer,
            teacher_tokenizer,
            student_ids[1:],
            teacher_ids[1:],
        )

        alignment = merge_alignments_simple(alignment)
        paired_groups = self.preparePairedGroups(
            alignment,
            student_logits.shape[0],
            teacher_logits.shape[0],
        )

        if self.loss_type == "p_kl":
            return self.computePKL(
                student_logits,
                teacher_logits,
                paired_groups,
                projection_matrix,
            )

        return self.computeHKL(
            student_logits,
            teacher_logits,
            paired_groups,
            token_map,
        )

    def forward(
        self,
        distiller,
        input_data,
        output_data,
        logging_output,
        batch_denom,
    ):
        teacher_type = distiller.teacher_model_type
        student_model = distiller.student_model
        teacher_model = distiller.teacher_model

        if self.args.model_type in ["qwen", "llama", "llama2", "mistral"]:
            student_outputs = student_model(
                input_ids=input_data["input_ids"],
                attention_mask=input_data["attention_mask"],
                position_ids=input_data.get("position_ids"),
            )
        else:
            student_outputs = student_model(
                input_ids=input_data["input_ids"],
                attention_mask=input_data["attention_mask"],
            )

        with torch.no_grad():
            teacher_model.eval()
            teacher_outputs = teacher_model(
                input_ids=input_data[f"teacher_{teacher_type}_input_ids"],
                attention_mask=input_data[
                    f"teacher_{teacher_type}_attention_mask"
                ],
                position_ids=input_data.get(
                    f"teacher_{teacher_type}_position_ids"
                ),
            )

        student_logits = student_outputs.logits
        teacher_logits = teacher_outputs.logits

        student_target = output_data["label"]
        teacher_target = output_data[f"teacher_{teacher_type}_label"]

        student_tokenizer = distiller.student_tokenizer
        teacher_tokenizer = distiller.teacher_tokenizers[teacher_type]

        projection_matrix = loadSparseProjectionMatrix(
            self.projection_path,
            student_logits.device,
            student_logits.shape[-1],
            teacher_logits.shape[-1],
        )

        token_map = None
        if self.loss_type == "h_kl":
            token_map = loadCommonTokenMap(
                self.projection_path,
                student_logits.device,
                student_logits.shape[-1],
                teacher_logits.shape[-1],
                self.common_threshold,
            )

        kd_loss = student_logits.new_zeros(())
        valid_samples = 0

        for batch_index in range(student_target.shape[0]):
            student_positions = torch.where(
                student_target[batch_index].ne(self.padding_id)
            )[0]
            teacher_positions = torch.where(
                teacher_target[batch_index].ne(self.padding_id)
            )[0]

            if student_positions.numel() < 2 or teacher_positions.numel() < 2:
                continue

            student_ids = input_data["input_ids"][
                batch_index,
                student_positions,
            ]
            teacher_ids = input_data[
                f"teacher_{teacher_type}_input_ids"
            ][batch_index, teacher_positions]

            student_answer_logits = student_logits[
                batch_index,
                student_positions[:-1],
            ]
            teacher_answer_logits = teacher_logits[
                batch_index,
                teacher_positions[:-1],
            ]

            sample_kd = self.computeSampleKD(
                student_answer_logits,
                teacher_answer_logits,
                student_ids,
                teacher_ids,
                student_tokenizer,
                teacher_tokenizer,
                projection_matrix,
                token_map,
            )

            kd_loss = kd_loss + sample_kd
            valid_samples += 1

        if valid_samples > 0:
            kd_loss = kd_loss / valid_samples

        ce_loss = self.compute_cross_entropy_loss(
            student_logits,
            student_target,
        )[0]

        scale = ce_loss.detach() / kd_loss.detach().clamp_min(1e-8)
        loss = ce_loss + scale * kd_loss

        accuracy = self.compute_token_accuracy(
            student_logits,
            student_target,
        )

        logging_output = self.record_logging_output(
            logging_output,
            batch_denom,
            {
                "loss": loss,
                "nll_loss": ce_loss,
                "kd_loss": kd_loss,
                "accuracy": accuracy,
            },
        )

        return loss / batch_denom, logging_output