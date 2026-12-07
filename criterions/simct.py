import inspect

import torch
import torch.nn.functional as F

from .cross_entropy_loss import CrossEntropyLoss


class SimCTDistillation(CrossEntropyLoss):
    def __init__(self, args, padding_id=-100):
        super().__init__(args, padding_id=padding_id)

        self.kd_rate = args.kd_rate
        self.temperature = args.kd_temperature

        self.rollout_temperature = args.simct_rollout_temperature
        self.rollout_top_p = args.simct_rollout_top_p
        self.rollout_max_new_tokens = args.simct_rollout_max_new_tokens

        self.max_length = args.max_length

        overlap_data = torch.load(
            args.simct_overlap_path,
            map_location="cpu",
        )

        self.student_overlap_ids = overlap_data[
            "student_ids"
        ].long()

        self.teacher_overlap_ids = overlap_data[
            "teacher_ids"
        ].long()

    @staticmethod
    def decode_one_token(tokenizer, token_id):
        return tokenizer.decode(
            [int(token_id)],
            skip_special_tokens=False,
            clean_up_tokenization_spaces=False,
        )

    def align_sequences_with_spans(
        self,
        teacher_label_ids,
        student_label_ids,
        teacher_tokenizer,
        student_tokenizer,
    ):
        teacher_label_ids = list(teacher_label_ids)
        student_label_ids = list(student_label_ids)

        if (
            len(teacher_label_ids) == 0
            or len(student_label_ids) == 0
        ):
            return []

        teacher_token_texts = [
            self.decode_one_token(
                teacher_tokenizer,
                token_id,
            )
            for token_id in teacher_label_ids
        ]

        student_token_texts = [
            self.decode_one_token(
                student_tokenizer,
                token_id,
            )
            for token_id in student_label_ids
        ]

        teacher_eos_token = teacher_tokenizer.eos_token
        student_eos_token = student_tokenizer.eos_token

        teacher_idx = 0
        student_idx = 0

        teacher_history = ""
        student_history = ""

        boundaries = []

        while (
            teacher_idx < len(teacher_token_texts)
            and student_idx < len(student_token_texts)
        ):
            teacher_current_text = teacher_token_texts[
                teacher_idx
            ]

            student_current_text = student_token_texts[
                student_idx
            ]

            eos_match = (
                teacher_current_text == teacher_eos_token
                and student_current_text == student_eos_token
            )

            if (
                teacher_history == student_history
                and (
                    teacher_current_text == student_current_text
                    or eos_match
                )
            ):
                boundaries.append(
                    (teacher_idx, student_idx)
                )

                teacher_history += teacher_current_text
                student_history += student_current_text

                teacher_idx += 1
                student_idx += 1

            elif len(teacher_history) > len(student_history):
                student_history += student_current_text
                student_idx += 1

            elif len(teacher_history) < len(student_history):
                teacher_history += teacher_current_text
                teacher_idx += 1

            else:
                teacher_history += teacher_current_text
                student_history += student_current_text

                teacher_idx += 1
                student_idx += 1

        if len(boundaries) == 0:
            return []

        segments = []

        for boundary_idx, (
            teacher_end_idx,
            student_end_idx,
        ) in enumerate(boundaries):
            if boundary_idx == 0:
                teacher_start = 0
                student_start = 0
            else:
                teacher_start = (
                    boundaries[boundary_idx - 1][0] + 1
                )

                student_start = (
                    boundaries[boundary_idx - 1][1] + 1
                )

            teacher_end = teacher_end_idx + 1
            student_end = student_end_idx + 1

            if (
                teacher_end > teacher_start
                and student_end > student_start
            ):
                segments.append(
                    (
                        teacher_start,
                        teacher_end,
                        student_start,
                        student_end,
                    )
                )

        return segments

    def build_virtual_vocabulary_logits(
        self,
        segments,
        student_logits,
        teacher_logits,
        student_label_ids,
        teacher_label_ids,
    ):
        student_overlap_ids = self.student_overlap_ids.to(
            student_logits.device
        )

        teacher_overlap_ids = self.teacher_overlap_ids.to(
            teacher_logits.device
        )

        span_segment_indices = [
            segment_idx
            for segment_idx, (
                teacher_start,
                teacher_end,
                student_start,
                student_end,
            ) in enumerate(segments)
            if (
                teacher_end - teacher_start > 1
                or student_end - student_start > 1
            )
        ]

        segment_to_span_dimension = {
            segment_idx: span_dimension
            for span_dimension, segment_idx
            in enumerate(span_segment_indices)
        }

        num_spans = len(span_segment_indices)

        student_rows = []
        teacher_rows = []

        for segment_idx, (
            teacher_start,
            teacher_end,
            student_start,
            student_end,
        ) in enumerate(segments):
            student_segment_logits = student_logits[
                student_start:student_end
            ]

            teacher_segment_logits = teacher_logits[
                teacher_start:teacher_end
            ]

            if (
                student_segment_logits.shape[0] == 0
                or teacher_segment_logits.shape[0] == 0
            ):
                continue

            student_overlap_logits = student_segment_logits[0][
                student_overlap_ids
            ]

            teacher_overlap_logits = teacher_segment_logits[0][
                teacher_overlap_ids
            ]

            if num_spans > 0:
                student_span_logits = torch.full(
                    (num_spans,),
                    -1e9,
                    dtype=student_overlap_logits.dtype,
                    device=student_logits.device,
                )

                teacher_span_logits = torch.full(
                    (num_spans,),
                    -1e9,
                    dtype=teacher_overlap_logits.dtype,
                    device=teacher_logits.device,
                )

                if segment_idx in segment_to_span_dimension:
                    span_dimension = (
                        segment_to_span_dimension[segment_idx]
                    )

                    current_student_ids = student_label_ids[
                        student_start:student_end
                    ]

                    current_teacher_ids = teacher_label_ids[
                        teacher_start:teacher_end
                    ]

                    student_self_logits = torch.stack(
                        [
                            student_segment_logits[
                                local_idx,
                                int(token_id),
                            ]
                            for local_idx, token_id
                            in enumerate(current_student_ids)
                        ]
                    )

                    teacher_self_logits = torch.stack(
                        [
                            teacher_segment_logits[
                                local_idx,
                                int(token_id),
                            ]
                            for local_idx, token_id
                            in enumerate(current_teacher_ids)
                        ]
                    )

                    student_span_logits[span_dimension] = (
                        student_self_logits.mean()
                    )

                    teacher_span_logits[span_dimension] = (
                        teacher_self_logits.mean()
                    )

                student_row = torch.cat(
                    [
                        student_overlap_logits,
                        student_span_logits,
                    ],
                    dim=-1,
                )

                teacher_row = torch.cat(
                    [
                        teacher_overlap_logits,
                        teacher_span_logits,
                    ],
                    dim=-1,
                )

            else:
                student_row = student_overlap_logits
                teacher_row = teacher_overlap_logits

            student_rows.append(student_row)
            teacher_rows.append(teacher_row)

        if len(student_rows) == 0:
            return None, None

        return (
            torch.stack(
                student_rows,
                dim=0,
            ),
            torch.stack(
                teacher_rows,
                dim=0,
            ),
        )

    def compute_reverse_kl(
        self,
        student_logits,
        teacher_logits,
    ):
        student_log_probs = F.log_softmax(
            student_logits.float() / self.temperature,
            dim=-1,
        )

        teacher_log_probs = F.log_softmax(
            teacher_logits.float() / self.temperature,
            dim=-1,
        )

        student_probs = student_log_probs.exp()

        reverse_kl = (
            student_probs
            * (
                student_log_probs
                - teacher_log_probs
            )
        ).sum(dim=-1)

        return reverse_kl.sum() * (self.temperature ** 2)

    def generate_student_rollouts(
        self,
        student_model,
        generation_input_ids,
        generation_attention_mask,
        student_tokenizer,
    ):
        was_training = student_model.training

        student_model.eval()

        with torch.no_grad():
            rollout_ids = student_model.generate(
                input_ids=generation_input_ids,
                attention_mask=generation_attention_mask,
                do_sample=True,
                temperature=self.rollout_temperature,
                top_p=self.rollout_top_p,
                top_k=0,
                max_new_tokens=self.rollout_max_new_tokens,
                pad_token_id=student_tokenizer.eos_token_id,
                eos_token_id=student_tokenizer.eos_token_id,
                use_cache=True,
            )

        if was_training:
            student_model.train()

        return rollout_ids

    def remove_after_eos(
        self,
        token_ids,
        eos_token_id,
    ):
        token_ids = token_ids.tolist()

        if eos_token_id in token_ids:
            eos_position = token_ids.index(eos_token_id)

            token_ids = token_ids[
                :eos_position
            ]

        return token_ids

    def trim_prompt_and_response(
        self,
        prompt_ids,
        response_ids,
    ):
        max_full_length = self.max_length + 1

        if len(prompt_ids) >= max_full_length:
            prompt_ids = prompt_ids[
                :max_full_length - 1
            ]

        available_response_length = (
            max_full_length - len(prompt_ids)
        )

        response_ids = response_ids[
            :available_response_length
        ]

        return prompt_ids, response_ids

    def prepare_model_inputs(
        self,
        prompt_ids,
        response_ids,
        device,
    ):
        prompt_ids, response_ids = (
            self.trim_prompt_and_response(
                prompt_ids,
                response_ids,
            )
        )

        full_ids = prompt_ids + response_ids

        if len(full_ids) < 2:
            return None

        full_ids = torch.tensor(
            full_ids,
            dtype=torch.long,
            device=device,
        )

        input_ids = full_ids[:-1].unsqueeze(0)
        labels = full_ids[1:]

        attention_mask = torch.ones_like(
            input_ids,
            dtype=torch.long,
        )

        response_start = max(
            len(prompt_ids) - 1,
            0,
        )

        response_mask = torch.zeros(
            labels.shape[0],
            dtype=torch.bool,
            device=device,
        )

        response_mask[response_start:] = True

        return {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "labels": labels,
            "response_mask": response_mask,
            "response_label_ids": labels[
                response_mask
            ].detach().cpu().tolist(),
        }

    def run_model(
        self,
        model,
        input_ids,
        attention_mask,
    ):
        if "position_ids" in inspect.signature(
            model.forward
        ).parameters:
            position_ids = torch.arange(
                input_ids.shape[1],
                dtype=torch.long,
                device=input_ids.device,
            ).unsqueeze(0)

            return model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                position_ids=position_ids,
            )

        return model(
            input_ids=input_ids,
            attention_mask=attention_mask,
        )

    def build_on_policy_sample(
        self,
        student_prompt_ids,
        sampled_response_ids,
        student_tokenizer,
        teacher_tokenizer,
        device,
    ):
        sampled_response_ids = self.remove_after_eos(
            sampled_response_ids,
            student_tokenizer.eos_token_id,
        )

        if len(sampled_response_ids) == 0:
            return None

        response_text = student_tokenizer.decode(
            sampled_response_ids,
            skip_special_tokens=True,
            clean_up_tokenization_spaces=False,
        )

        if len(response_text) == 0:
            return None

        prompt_text = student_tokenizer.decode(
            student_prompt_ids,
            skip_special_tokens=True,
            clean_up_tokenization_spaces=False,
        )

        student_response_ids = list(
            sampled_response_ids
        )

        student_response_ids.append(
            student_tokenizer.eos_token_id
        )

        teacher_prompt_ids = teacher_tokenizer.encode(
            prompt_text,
            add_special_tokens=False,
        )

        teacher_response_ids = teacher_tokenizer.encode(
            response_text,
            add_special_tokens=False,
        )

        teacher_response_ids.append(
            teacher_tokenizer.eos_token_id
        )

        student_data = self.prepare_model_inputs(
            prompt_ids=list(student_prompt_ids),
            response_ids=student_response_ids,
            device=device,
        )

        teacher_data = self.prepare_model_inputs(
            prompt_ids=teacher_prompt_ids,
            response_ids=teacher_response_ids,
            device=device,
        )

        if student_data is None or teacher_data is None:
            return None

        return student_data, teacher_data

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

        teacher_model_type = distiller.teacher_model_type

        student_tokenizer = distiller.student_tokenizer

        teacher_tokenizer = distiller.teacher_tokenizers[
            teacher_model_type
        ]

        generation_input_ids = input_data[
            "generation_input_ids"
        ]

        generation_attention_mask = input_data[
            "generation_attention_mask"
        ]

        rollout_ids = self.generate_student_rollouts(
            student_model=student_model,
            generation_input_ids=generation_input_ids,
            generation_attention_mask=generation_attention_mask,
            student_tokenizer=student_tokenizer,
        )

        generation_input_length = (
            generation_input_ids.shape[1]
        )

        kd_loss = (
            next(student_model.parameters()).sum()
            * 0.0
        )

        valid_sample_num = 0

        for batch_idx in range(
            generation_input_ids.shape[0]
        ):
            prompt_mask = generation_attention_mask[
                batch_idx
            ].bool()

            student_prompt_ids = generation_input_ids[
                batch_idx
            ][prompt_mask].detach().cpu().tolist()

            sampled_response_ids = rollout_ids[
                batch_idx,
                generation_input_length:,
            ].detach().cpu()

            sample_data = self.build_on_policy_sample(
                student_prompt_ids=student_prompt_ids,
                sampled_response_ids=sampled_response_ids,
                student_tokenizer=student_tokenizer,
                teacher_tokenizer=teacher_tokenizer,
                device=next(
                    student_model.parameters()
                ).device,
            )

            if sample_data is None:
                continue

            student_data, teacher_data = sample_data

            student_outputs = self.run_model(
                model=student_model,
                input_ids=student_data["input_ids"],
                attention_mask=student_data[
                    "attention_mask"
                ],
            )

            student_response_logits = (
                student_outputs.logits[0][
                    student_data["response_mask"]
                ]
            )

            with torch.no_grad():
                teacher_model.eval()

                teacher_outputs = self.run_model(
                    model=teacher_model,
                    input_ids=teacher_data["input_ids"],
                    attention_mask=teacher_data[
                        "attention_mask"
                    ],
                )

                teacher_response_logits = (
                    teacher_outputs.logits[0][
                        teacher_data["response_mask"]
                    ]
                )

            teacher_response_logits = (
                teacher_response_logits.to(
                    student_response_logits.device
                )
            )

            student_label_ids = student_data[
                "response_label_ids"
            ]

            teacher_label_ids = teacher_data[
                "response_label_ids"
            ]

            segments = self.align_sequences_with_spans(
                teacher_label_ids=teacher_label_ids,
                student_label_ids=student_label_ids,
                teacher_tokenizer=teacher_tokenizer,
                student_tokenizer=student_tokenizer,
            )

            if len(segments) == 0:
                continue

            (
                student_virtual_logits,
                teacher_virtual_logits,
            ) = self.build_virtual_vocabulary_logits(
                segments=segments,
                student_logits=student_response_logits,
                teacher_logits=teacher_response_logits,
                student_label_ids=student_label_ids,
                teacher_label_ids=teacher_label_ids,
            )

            if student_virtual_logits is None:
                continue

            sample_kd_loss = self.compute_reverse_kl(
                student_logits=student_virtual_logits,
                teacher_logits=(
                    teacher_virtual_logits.detach()
                ),
            )

            kd_loss = kd_loss + sample_kd_loss
            valid_sample_num += 1

        loss = self.kd_rate * kd_loss

        zero_log_value = loss.detach() * 0.0

        log = {
            "loss": loss,
            "nll_loss": zero_log_value,
            "kd_loss": kd_loss,
            "accuracy": zero_log_value,
        }

        logging_output = self.record_logging_output(
            logging_output,
            batch_denom,
            log,
        )

        return loss / batch_denom, logging_output