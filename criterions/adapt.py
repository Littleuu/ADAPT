import torch
from .cross_entropy_loss import CrossEntropyLoss
import torch.nn.functional as F
import networkx as nx
from scipy.optimize import linear_sum_assignment
from geomloss import SamplesLoss
import ot
from torch import nn
from collections import defaultdict
from scipy.sparse import coo_matrix
from .various_divergence import VariousDivergence
from transformers import PreTrainedTokenizer
from typing import List, Tuple
import transformers
import re
import os
import json
import hashlib
import inspect

specialtokens = {
    "gpt2": "Ġ", 
    "llama": "▁",
    "qwen": "Ġ",
    "deepseek": "Ġ",
    "pythia": "Ġ",
    "opt": "Ġ",
    "qwen3": "Ġ",
    }

def merge_alignments_simple(alignment):
    merged = []

    for s_idx, t_indices in alignment:
        s_set = set([s_idx])
        t_set = set(t_indices)

        merged_into = []
        remaining = []

        for s_group, t_group in merged:
            if s_set & s_group or t_set & t_group:
                s_set |= s_group
                t_set |= t_group
                merged_into.append((s_group, t_group))
            else:
                remaining.append((s_group, t_group))

        remaining.append((s_set, t_set))
        merged = remaining

    return [(sorted(list(s)), sorted(list(t))) for s, t in merged]

def get_token_spans(text: str, id_list: List[int], tokenizer: PreTrainedTokenizer) -> List[Tuple[int, int]]:
    encoding = tokenizer(
        text,
        return_offsets_mapping=True,
        add_special_tokens=False
    )
    offsets = encoding["offset_mapping"]
    ids = encoding["input_ids"]
    
    if len(offsets) > len(id_list):
        offsets = offsets[:len(id_list)]
        ids = encoding["input_ids"][:len(id_list)]
    return offsets, ids

def align_tokenizers(
    text: str,
    student_tokenizer: PreTrainedTokenizer,
    teacher_tokenizer: PreTrainedTokenizer,
    student_ids: List[int],
    teacher_ids: List[int],
):
    student_spans, stu_ids_ = get_token_spans(text, student_ids, student_tokenizer)
    teacher_spans, tea_ids_ = get_token_spans(text, teacher_ids, teacher_tokenizer)

    if len(student_spans) == 0 or len(teacher_spans) == 0:
        return [], len(stu_ids_), len(tea_ids_)

    end_s = student_spans[-1][1]
    end_t = teacher_spans[-1][1]
    end = min(end_s, end_t)

    stu_valid = [i for i, (_, b) in enumerate(student_spans) if b <= end]
    tea_valid = [i for i, (_, b) in enumerate(teacher_spans) if b <= end]

    if len(stu_valid) == 0 or len(tea_valid) == 0:
        return [], len(stu_ids_), len(tea_ids_)

    def span_overlaps(s_start, s_end, t_start, t_end):
        if t_start == t_end:
            return s_start <= t_start < s_end
        if s_start == s_end:
            return t_start <= s_start < t_end
        return not (t_end <= s_start or t_start >= s_end)

    alignment = []
    for i in stu_valid:
        s_start, s_end = student_spans[i]
        matching_teacher = []
        for k in tea_valid:
            t_start, t_end = teacher_spans[k]
            if span_overlaps(s_start, s_end, t_start, t_end):
                matching_teacher.append(k)
        if matching_teacher:
            alignment.append((i, matching_teacher))

    if len(alignment) == 0:
        return [], len(stu_ids_), len(tea_ids_)

    return alignment, len(stu_ids_), len(tea_ids_)



def detect_next_token(K, mask_id, tokenizer_A, tokenizer_B, stu_label_ids, tea_label_ids, tea_idx, next_stu_ids, next_tea_ids, student_per_step_logit, teacher_logits, teacher_logits_projected, align_idx0, teacher_special_token, student_special_token, start=False):
    back_logit = student_per_step_logit if student_per_step_logit.size(0) > teacher_logits_projected.size(0) else teacher_logits_projected
    if len(next_stu_ids) == 1 and len(next_tea_ids) == 1:
        if start:
            aligned_vec = torch.full_like(back_logit[next_tea_ids[0]], mask_id)
            topk_values, topk_indices = torch.topk(align_idx0[0], k=K, dim=-1)
            token_ids = topk_indices.tolist()
            scores = topk_values.tolist()
            for j in range(K):
                tea_token = tokenizer_B.convert_ids_to_tokens(token_ids[j])
                if tea_token != teacher_special_token:
                    tea_token = re.sub(f"^{teacher_special_token}", "", tea_token)
                else:
                    tea_token = re.sub(f"^{teacher_special_token}", student_special_token, tea_token)
                corres_stu_token_id = tokenizer_A.convert_tokens_to_ids(tea_token)
                if corres_stu_token_id != tokenizer_A.unk_token_id:
                    if aligned_vec[corres_stu_token_id] == mask_id:
                        aligned_vec[corres_stu_token_id] = scores[j]
                else:
                    new_id = tokenizer_A.encode(tea_token, add_special_tokens=False)
                    if aligned_vec[new_id[0]] == mask_id:
                        aligned_vec[new_id[0]] = scores[j]
            tokenizer_aligned_teacher_logit = align_idx0[0]
        else:
            aligned_vec = teacher_logits_projected[tea_idx]  
            tokenizer_aligned_teacher_logit = teacher_logits[tea_idx] 
    elif len(next_stu_ids) == 1 and len(next_tea_ids) > 1:
        prev_id = tea_label_ids[next_tea_ids[:-1]] 
        prev_token_list = tokenizer_B.convert_ids_to_tokens(prev_id)
        prev_token = "".join(prev_token_list)
        aligned_vec = torch.full_like(back_logit[next_tea_ids[0]], mask_id)
        topk_values, topk_indices = torch.topk(teacher_logits[next_tea_ids[-2]], k=K, dim=-1) 
        token_ids = topk_indices.tolist()
        scores = topk_values.tolist()
        for j in range(K):
            cur_token = tokenizer_B.convert_ids_to_tokens(token_ids[j])
            new_token = prev_token + cur_token
            convert_token = re.sub(f"^{teacher_special_token}", student_special_token, new_token)
            new_id = tokenizer_A.convert_tokens_to_ids(convert_token)
            if new_id != tokenizer_A.unk_token_id:
                if aligned_vec[new_id] == mask_id:
                    aligned_vec[new_id] = scores[j]
            else:
                convert_token_ = new_token.replace(teacher_special_token, " ")
                new_id = tokenizer_A.encode(convert_token_, add_special_tokens=False)
                if aligned_vec[new_id[0]] == mask_id:
                    aligned_vec[new_id[0]] = scores[j]
        tokenizer_aligned_teacher_logit = teacher_logits[next_tea_ids[-2]]
    elif len(next_stu_ids) > 1 and len(next_tea_ids) > 1:
        stu_token = tokenizer_A.convert_ids_to_tokens([stu_label_ids[next_stu_ids[0]]])[0]
        tea_token = tokenizer_B.convert_ids_to_tokens([tea_label_ids[next_tea_ids[0]]])
        if tea_idx == 0 and tea_token != teacher_special_token:
            tea_token = re.sub(f"^{teacher_special_token}", "", tea_token[0])
        else:
            tea_token = re.sub(f"^{teacher_special_token}", student_special_token, tea_token[0])
        aligned_vec = torch.full_like(back_logit[tea_idx], mask_id)
        if tea_token.startswith(stu_token):
            if start:
                topk_values, topk_indices = torch.topk(align_idx0[0], k=K, dim=-1)
                tokenizer_aligned_teacher_logit = align_idx0[0]
            else:
                topk_values, topk_indices = torch.topk(teacher_logits[tea_idx], k=K, dim=-1)
                tokenizer_aligned_teacher_logit = teacher_logits[tea_idx]
            token_ids = topk_indices.tolist()
            scores = topk_values.tolist()
            for j in range(K):
                cur_tea_token = tokenizer_B.convert_ids_to_tokens(token_ids[j])
                if start and cur_tea_token != teacher_special_token:
                    convert_token_ = re.sub(f"^{teacher_special_token}", "", cur_tea_token)
                else:
                    convert_token_ = re.sub(f"^{teacher_special_token}", student_special_token, cur_tea_token)
                corres_stu_token_id = tokenizer_A.convert_tokens_to_ids(convert_token_)
                if corres_stu_token_id != tokenizer_A.unk_token_id:
                    if aligned_vec[corres_stu_token_id] == mask_id:
                        aligned_vec[corres_stu_token_id] = scores[j]
                else:
                    convert_token_ = re.sub(f"^{student_special_token}", " ", convert_token_)
                    new_id = tokenizer_A.encode(convert_token_, add_special_tokens=False)
                    if aligned_vec[new_id[0]] == mask_id:
                        aligned_vec[new_id[0]] = scores[j]
        elif stu_token.startswith(tea_token):
            topk_values, topk_indices = torch.topk(teacher_logits[next_tea_ids[0]], k=K, dim=-1)
            token_ids = topk_indices.tolist()
            scores = topk_values.tolist()
            for j in range(K):
                next_tea_token = tokenizer_B.convert_ids_to_tokens(token_ids[j])
                combine_token = tea_token + next_tea_token
                corres_stu_token_id = tokenizer_A.convert_tokens_to_ids(combine_token)
                if corres_stu_token_id != tokenizer_A.unk_token_id:
                    if aligned_vec[corres_stu_token_id] == mask_id:
                        aligned_vec[corres_stu_token_id] = scores[j]
                else:
                    convert_token_ = re.sub(f"^{student_special_token}", " ", combine_token)
                    new_id = tokenizer_A.encode(convert_token_, add_special_tokens=False)
                    if aligned_vec[new_id[0]] == mask_id:
                        aligned_vec[new_id[0]] = scores[j]
            tokenizer_aligned_teacher_logit = teacher_logits[next_tea_ids[0]]
        else:
            aligned_vec = teacher_logits_projected[tea_idx]
            tokenizer_aligned_teacher_logit = teacher_logits[tea_idx]
    elif len(next_stu_ids) > 1 and len(next_tea_ids) == 1:
        aligned_vec = torch.full_like(back_logit[tea_idx], mask_id)
        if start:
            topk_values, topk_indices = torch.topk(align_idx0[0], k=K, dim=-1)
            tokenizer_aligned_teacher_logit = align_idx0[0]
        else:
            topk_values, topk_indices = torch.topk(teacher_logits[tea_idx], k=K, dim=-1)
            tokenizer_aligned_teacher_logit = teacher_logits[tea_idx]
        token_ids = topk_indices.tolist()
        scores = topk_values.tolist()
        for j in range(K):
            cur_tea_token = tokenizer_B.convert_ids_to_tokens(token_ids[j])
            if start and cur_tea_token != teacher_special_token:
                convert_token_ = re.sub(f"^{teacher_special_token}", "", cur_tea_token)
            else:
                convert_token_ = re.sub(f"^{teacher_special_token}", student_special_token, cur_tea_token)
            corres_stu_token_id = tokenizer_A.convert_tokens_to_ids(convert_token_)
            if corres_stu_token_id != tokenizer_A.unk_token_id:
                if aligned_vec[corres_stu_token_id] == mask_id:
                    aligned_vec[corres_stu_token_id] = scores[j]
            else:
                convert_token_ = re.sub(f"^{student_special_token}", " ", convert_token_)
                new_id = tokenizer_A.encode(convert_token_, add_special_tokens=False)
                if aligned_vec[new_id[0]] == mask_id:
                    aligned_vec[new_id[0]] = scores[j]
    else:
        aligned_vec = teacher_logits_projected[tea_idx]
        tokenizer_aligned_teacher_logit = teacher_logits[tea_idx]
    return aligned_vec, tokenizer_aligned_teacher_logit

def sliding_window_align_onlyQ(args,K, mask_id, tokenizer_A, tokenizer_B, stu_label_ids, tea_label_ids, alignment, student_per_step_logit, teacher_logits, teacher_logits_projected, teacher_special_token, student_special_token, align_idx0):
    aligned_logits = []
    tokenizer_aligned_teacher_logits = []
    tot = 0
    tea_idx = 0
    next_stu_ids, next_tea_ids = alignment[0]
    aligned_vec, tokenizer_aligned_teacher_logit = detect_next_token(K, mask_id, tokenizer_A, tokenizer_B, stu_label_ids, tea_label_ids, tea_idx, next_stu_ids, next_tea_ids, student_per_step_logit, \
        teacher_logits, teacher_logits_projected, align_idx0, teacher_special_token, student_special_token, start=True)
    aligned_logits.append(aligned_vec.unsqueeze(0))
    tokenizer_aligned_teacher_logits.append(tokenizer_aligned_teacher_logit.unsqueeze(0))
    back_logit = student_per_step_logit if student_per_step_logit.size(0) > teacher_logits_projected.size(0) else teacher_logits_projected
    for g in range(len(alignment)):
        stu_ids, tea_ids = alignment[g]
        if g+1 < len(alignment):
            next_stu_ids, next_tea_ids = alignment[g+1]
        else:
            next_stu_ids, next_tea_ids = [], []
        if g-1 > 0:
            prev_stu_ids, prev_tea_ids = alignment[g-1]
        else:
            prev_tea_ids = None

        if len(stu_ids) == 1 and len(tea_ids) == 1:
            tea_idx = tea_ids[0]
        elif len(stu_ids) == 1 and len(tea_ids) > 1:
            tea_idx = tea_ids[-1]
        elif len(stu_ids) > 1:
            tea_idx = tea_ids[-1]
            prev_aligned_vec = torch.full_like(back_logit[stu_ids[:-1]], mask_id)
            if len(tea_ids) > 1:
                prev_token_list = tokenizer_B.convert_ids_to_tokens(tea_label_ids[tea_ids[:-1]])
                prev_token = "".join(prev_token_list)
                if tea_ids[0] == 0 and prev_token != teacher_special_token:
                    prev_token = re.sub(f"^{teacher_special_token}", "", prev_token)
                else:
                    prev_token = re.sub(f"^{teacher_special_token}", student_special_token, prev_token)
                topk_values, topk_indices = torch.topk(teacher_logits[tea_ids[-2]], k=K, dim=-1)
                token_ids = topk_indices.tolist()
                scores = topk_values.tolist()
                for j in range(K):
                    cur_tea_token = tokenizer_B.convert_ids_to_tokens(token_ids[j])
                    cur_tea_token = re.sub(f"^{teacher_special_token}", student_special_token, cur_tea_token)
                    combine_token = prev_token + cur_tea_token
                    corres_stu_token_id = tokenizer_A.convert_tokens_to_ids(combine_token)
                    if corres_stu_token_id != tokenizer_A.unk_token_id:
                        if prev_aligned_vec[0,corres_stu_token_id] == mask_id:
                            prev_aligned_vec[0,corres_stu_token_id] = scores[j]
                    else:
                        convert_token_ = re.sub(f"^{student_special_token}", " ", combine_token)
                        new_id = tokenizer_A.encode(convert_token_, add_special_tokens=False)
                        if len(new_id) == 1:
                            if prev_aligned_vec[0,corres_stu_token_id] == mask_id:
                                prev_aligned_vec[0,corres_stu_token_id] = scores[j]
                        else:
                            for i in range(len(stu_ids)-1):
                                if (i+1) < len(new_id):
                                    if prev_aligned_vec[i, new_id[i+1]] == mask_id:
                                        prev_aligned_vec[i, new_id[i+1]] = scores[j]
                tokenizer_aligned_teacher_logits += [teacher_logits[tea_ids[-2]].unsqueeze(0)] * (len(stu_ids) - 1)
            elif len(tea_ids) == 1:
                prev_token = ""
                if prev_tea_ids:
                    topk_values, topk_indices = torch.topk(teacher_logits[prev_tea_ids[-1]], k=K, dim=-1)
                    tokenizer_aligned_teacher_logits += [teacher_logits[prev_tea_ids[-1]].unsqueeze(0)] * (len(stu_ids) - 1)
                else:
                    topk_values, topk_indices = torch.topk(align_idx0[0], k=K, dim=-1)
                    tokenizer_aligned_teacher_logits += [align_idx0[0].unsqueeze(0)] * (len(stu_ids) - 1)
                token_ids = topk_indices.tolist()
                scores = topk_values.tolist()
                for j in range(K):
                    cur_tea_token = tokenizer_B.convert_ids_to_tokens(token_ids[j])
                    if tea_ids[0] == 0 and cur_tea_token != teacher_special_token:
                        cur_tea_token = re.sub(f"^{teacher_special_token}", "", cur_tea_token)
                    else:
                        cur_tea_token = re.sub(f"^{teacher_special_token}", student_special_token, cur_tea_token)
                    combine_token = prev_token + cur_tea_token
                    convert_token_ = re.sub(f"^{student_special_token}", " ", combine_token)
                    new_id = tokenizer_A.encode(convert_token_, add_special_tokens=False)
                    if len(new_id) > 1:
                        for i in range(len(stu_ids)-1):
                            if (i+1) < len(new_id):
                                if prev_aligned_vec[i, new_id[i+1]] == mask_id:
                                    prev_aligned_vec[i, new_id[i+1]] = scores[j]
            aligned_logits.append(prev_aligned_vec)
        aligned_vec, tokenizer_aligned_teacher_logit = detect_next_token(K, mask_id, tokenizer_A, tokenizer_B, stu_label_ids, tea_label_ids, tea_idx, next_stu_ids, next_tea_ids, student_per_step_logit, \
            teacher_logits, teacher_logits_projected, align_idx0, teacher_special_token, student_special_token, start=False)            
        aligned_logits.append(aligned_vec.unsqueeze(0))
        tokenizer_aligned_teacher_logits.append(tokenizer_aligned_teacher_logit.unsqueeze(0))
    aligned_output = torch.cat(aligned_logits, dim=0)
    tokenizer_aligned_output = torch.cat(tokenizer_aligned_teacher_logits, dim=0)
    return aligned_output, tokenizer_aligned_output


class SWordLogitDistillation(CrossEntropyLoss):
    def __init__(self, args, padding_id=-100) -> None:
        super().__init__(args, padding_id=padding_id)
        self.kd_rate = args.kd_rate
        self.kd_temp = args.kd_temperature
        self.K = args.K
        self.padding_id = padding_id
        self.args = args

        self.local_word_k = getattr(args, "local_word_k", 4)
        self.local_word_temp = getattr(args, "local_word_temp", self.kd_temp)
        self.local_word_max_new_tokens = getattr(args, "local_word_max_new_tokens", 8) 
        self.teacher_rollout_temperature = getattr(args, "teacher_rollout_temperature", 0.8)
        self.teacher_rollout_top_p = getattr(args, "teacher_rollout_top_p", 0.9)
        self.teacher_rollout_max_attempts = getattr(args, "teacher_rollout_max_attempts", self.local_word_k * 8)
            
    def forward(
        self, 
        distiller, 
        input_data, 
        output_data, 
        logging_output, 
        batch_denom, 
    ):
        model = distiller.student_model
        teacher_model = distiller.teacher_model
        self.distiller = distiller
        
        if "position_ids" in inspect.signature(model.forward).parameters:
            outputs = model(
                input_ids=input_data["input_ids"],
                attention_mask=input_data["attention_mask"],
                position_ids=input_data.get("position_ids", None),
                output_hidden_states=False
            )
        else:
            outputs = model(
                input_ids=input_data["input_ids"],
                attention_mask=input_data["attention_mask"],
                output_hidden_states=False
            )
        logits = outputs.logits
                    
        with torch.no_grad():
            teacher_model.eval()
            teacher_outputs = teacher_model(
                input_data[f"teacher_{distiller.teacher_model_type}_input_ids"],
                attention_mask=input_data[f"teacher_{distiller.teacher_model_type}_attention_mask"],
                position_ids=input_data.get(f"teacher_{distiller.teacher_model_type}_position_ids", None), 
                output_hidden_states=False
            )
            
        log = {}
        
        Q = distiller.Q
        kd_loss, log = self.compute_hybrid_sedi_sword_loss(
            Q, model, teacher_model, outputs, teacher_outputs,
            input_data, output_data, distiller, log
        )
        
        log["kd_loss"] = kd_loss
        
        ce_loss = self.compute_cross_entropy_loss(
            outputs.logits, output_data["label"], log=log
        )[0]
        log["nll_loss"] = ce_loss
        
        loss = (1.0 - self.kd_rate) * ce_loss + self.kd_rate * kd_loss
        log["loss"] = loss

        accuracy = self.compute_token_accuracy(
            logits, output_data["label"], 
        )
        log["accuracy"] = accuracy

        logging_output = self.record_logging_output(
            logging_output, batch_denom, log
        )
        
        return loss / batch_denom, logging_output
    
    def compute_forward_kl_divergence(
        self, 
        logits, 
        teacher_logits, 
        target, 
        reduction="sum", 
        log=None, 
        use_tea_temp=False
    ):
        logits = logits / self.kd_temp
        teacher_logits = teacher_logits / self.kd_temp
        teacher_logits = teacher_logits / self.tea_temp if use_tea_temp else teacher_logits

        lprobs = torch.log_softmax(logits, -1)
        teacher_probs = torch.softmax(teacher_logits, -1)
        teacher_lprobs = torch.log_softmax(teacher_logits, -1)
        kld = (teacher_probs * (teacher_lprobs - lprobs))
        inf_mask = logits.isinf()
        kld = kld.masked_fill_(inf_mask, 0.0).sum(-1)
        
        if reduction == "sum":
            pad_mask = target.eq(self.padding_id)
            kld = kld.masked_fill_(pad_mask, 0.0)
            kld = kld.sum()

            if log is not None:
                log["forward_kl"] = kld

        return kld
    
    #保证只生成一个word
    def truncate_to_first_lexical_unit(self, text: str) -> str:
        if text is None or len(text) == 0:
            return ""

        text = text.replace("\n", " ").replace("\t", " ")

        n = len(text)
        i = 0

        while i < n and text[i].isspace():
            i += 1

        if i >= n:
            return ""

        boundary_chars = set(".,;:!?，。！？；：()[]{}\"'“”‘’")

        if text[i] in boundary_chars:
            return ""

        j = i
        while j < n:
            ch = text[j]
            if ch.isspace():
                break
            if ch in boundary_chars:
                break
            j += 1

        word = text[i:j]
        if len(word.strip()) == 0:
            return ""

        leading = " " if i > 0 else ""

        return leading + word
    
    def is_bad_candidate_text(self, text: str) -> bool:
        if text is None:
            return True

        if len(text.strip()) == 0:
            return True

        if "\n" in text or "\t" in text:
            return True

        if re.search(r" {2,}", text):
            return True

        if re.fullmatch(r"\s*[\.,;:!\?，。！？；：\(\)\[\]\{\}\"'“”‘’]+\s*", text):
            return True

        return False
    
    def get_cached_teacher_candidates(
        self,
        teacher_model,
        teacher_tokenizer,
        student_tokenizer,
        teacher_prefix_ids,
        device,
    ):
        cache_dir = os.environ.get(
            "ADAPT_ROLLOUT_CACHE_DIR", ""
        )

        # 不启用缓存时，保持原来的行为
        if not cache_dir:
            return self.rollout_group_candidates_from_teacher(
                teacher_model,
                teacher_tokenizer,
                student_tokenizer,
                teacher_prefix_ids,
                device,
            )

        os.makedirs(cache_dir, exist_ok=True)

        # 使用完整 Teacher Prefix 及配置生成缓存 Key
        prefix_list = teacher_prefix_ids.detach().cpu().tolist()

        cache_config = {
            "teacher": str(self.args.teacher_model_path),
            "student": str(self.args.model_path),
            "prefix": prefix_list,
            "local_word_k": self.local_word_k,
            "max_new_tokens": self.local_word_max_new_tokens,
            "temperature": self.teacher_rollout_temperature,
            "top_p": self.teacher_rollout_top_p,
            "max_attempts": self.teacher_rollout_max_attempts,
            "cache_version": 1,
        }

        key = hashlib.sha256(
            json.dumps(
                cache_config,
                sort_keys=True
            ).encode("utf-8")
        ).hexdigest()

        cache_path = os.path.join(cache_dir, key + ".pt")

        # 缓存命中：直接加载
        if os.path.exists(cache_path):
            # print("[ADAPT CACHE HIT]", flush=True)
            saved = torch.load(
                cache_path,
                map_location="cpu",
                weights_only=True,
            )

            candidates = []

            for c in saved:
                candidates.append({
                    "text": c["text"],
                    "teacher_ids": c["teacher_ids"].to(device),
                    "student_ids": c["student_ids"].to(device),
                    "teacher_logp": c["teacher_logp"].to(device),
                    "source": c["source"],
                })

            return candidates

        # print("[ADAPT CACHE MISS]", flush=True)
        candidates = self.rollout_group_candidates_from_teacher(
            teacher_model,
            teacher_tokenizer,
            student_tokenizer,
            teacher_prefix_ids,
            device,
        )

        saved = []

        for c in candidates:
            saved.append({
                "text": c["text"],
                "teacher_ids": c["teacher_ids"].detach().cpu(),
                "student_ids": c["student_ids"].detach().cpu(),
                "teacher_logp": c["teacher_logp"].detach().cpu(),
                "source": c["source"],
            })

        # 先写临时文件，再原子替换，避免写入中断
        tmp_path = cache_path + f".{os.getpid()}.tmp"

        torch.save(saved, tmp_path)
        os.replace(tmp_path, cache_path)

        return candidates
    def rollout_group_candidates_from_teacher(
        self,
        teacher_model,
        teacher_tokenizer,
        student_tokenizer,
        teacher_prefix_ids,
        device,
    ):
        candidates = []
        seen = set()

        was_training = teacher_model.training
        teacher_model.eval()

        max_attempts = max(self.teacher_rollout_max_attempts, self.local_word_k)
        remaining_attempts = max_attempts

        while len(candidates) < self.local_word_k and remaining_attempts > 0:
            batch_n = min(
                self.local_word_k - len(candidates),
                remaining_attempts,
            )
            remaining_attempts -= batch_n

            with torch.no_grad():
                gen_out = teacher_model.generate(
                    input_ids=teacher_prefix_ids.unsqueeze(0).expand(batch_n, -1),
                    attention_mask=torch.ones(
                        batch_n,
                        teacher_prefix_ids.size(0),
                        device=device,
                        dtype=torch.long,
                    ),
                    max_new_tokens=self.local_word_max_new_tokens,
                    do_sample=True,
                    top_p=self.teacher_rollout_top_p,
                    temperature=self.teacher_rollout_temperature,
                    pad_token_id=teacher_tokenizer.eos_token_id,
                    eos_token_id=teacher_tokenizer.eos_token_id,
                    return_dict_in_generate=True,
                    output_scores=False,   # 这里不再用 generate scores 算 logp
                )

            sequences = gen_out.sequences

            for seq_idx in range(sequences.size(0)):
                gen_ids = sequences[seq_idx]
                new_ids = gen_ids[teacher_prefix_ids.size(0):]

                if new_ids.numel() == 0:
                    continue

                gen_text = teacher_tokenizer.decode(
                    new_ids,
                    skip_special_tokens=True,
                )

                cand_text = self.truncate_to_first_lexical_unit(gen_text)

                if self.is_bad_candidate_text(cand_text):
                    continue

                # 去重时把多个空白规范化
                key = " ".join(cand_text.strip().split())
                if key in seen:
                    continue
                seen.add(key)

                teacher_ids = teacher_tokenizer.encode(
                    cand_text,
                    add_special_tokens=False,
                )
                student_ids = student_tokenizer.encode(
                    cand_text,
                    add_special_tokens=False,
                )

                if len(teacher_ids) == 0 or len(student_ids) == 0:
                    continue

                teacher_ids_tensor = torch.tensor(
                    teacher_ids,
                    device=device,
                    dtype=teacher_prefix_ids.dtype,
                )

                student_ids_tensor = torch.tensor(
                    student_ids,
                    device=device,
                    dtype=teacher_prefix_ids.dtype,
                )

                # 关键修改：
                # 不再用 generate 的 scores 对 re-encode 后的 token 算 logp。
                # 而是直接 teacher_prefix + cand_ids 重新 forward 一次，稳定计算 teacher_logp。
                with torch.inference_mode():
                    teacher_logp = self.candidate_logprob(
                        teacher_model,
                        teacher_prefix_ids,
                        teacher_ids_tensor,
                    ).detach()

                if not torch.isfinite(teacher_logp):
                    continue

                candidates.append({
                    "text": cand_text,
                    "teacher_ids": teacher_ids_tensor,
                    "student_ids": student_ids_tensor,
                    "teacher_logp": teacher_logp,
                    "source": "teacher_rollout",
                })

                if len(candidates) >= self.local_word_k:
                    break

        if was_training:
            teacher_model.train()

        return candidates

    def candidate_logprob(
        self,
        model,
        prefix_ids,
        cand_ids,
    ):
        input_ids = torch.cat(
            [prefix_ids, cand_ids],
            dim=0
        ).unsqueeze(0)

        attention_mask = torch.ones_like(input_ids)

        outputs = model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            output_hidden_states=False,
            use_cache=False,
        )

        logits = outputs.logits[0]

        prefix_len = prefix_ids.size(0)
        cand_len = cand_ids.size(0)

        pred_logits = logits[prefix_len - 1 : prefix_len - 1 + cand_len]
        log_probs = F.log_softmax(pred_logits, dim=-1)

        token_log_probs = log_probs.gather(
            dim=-1,
            index=cand_ids.unsqueeze(-1)
        ).squeeze(-1)

        return token_log_probs.sum()

    def original_group_teacher_logprob_from_logits(
        self,
        tea_per_step_logits,
        tea_input_ids,
        t_group,
    ):
        token_logps = []

        for t in t_group:
            token_pos = t + 1

            if token_pos <= 0 or token_pos >= tea_input_ids.size(0):
                continue

            pred_pos = token_pos - 1
            token_id = tea_input_ids[token_pos]

            step_logits = tea_per_step_logits[pred_pos]
            step_log_probs = F.log_softmax(step_logits, dim=-1)

            token_logps.append(step_log_probs[token_id])

        if len(token_logps) == 0:
            return None

        return torch.stack(token_logps).sum().detach()

    def compute_m2m_local_word_kl_loss(
        self,
        student_model,
        teacher_model,
        student_tokenizer,
        teacher_tokenizer,
        stu_input_ids,
        tea_input_ids,
        tea_per_step_logits,
        merged,
    ):
        local_losses = []

        for s_group, t_group in merged:
            # 只处理 non-1-to-1 group
            if len(s_group) == 1 and len(t_group) == 1:
                continue

            s_start = s_group[0] + 1
            t_start = t_group[0] + 1

            if s_start <= 0 or t_start <= 0:
                continue

            student_prefix_ids = stu_input_ids[:s_start]
            teacher_prefix_ids = tea_input_ids[:t_start]

            candidates = self.get_cached_teacher_candidates(
                teacher_model=teacher_model,
                teacher_tokenizer=teacher_tokenizer,
                student_tokenizer=student_tokenizer,
                teacher_prefix_ids=teacher_prefix_ids,
                device=stu_input_ids.device,
            )

            orig_teacher_ids = [
                int(tea_input_ids[j + 1])
                for j in t_group
                if j + 1 < tea_input_ids.size(0)
            ]

            orig_student_ids = [
                int(stu_input_ids[j + 1])
                for j in s_group
                if j + 1 < stu_input_ids.size(0)
            ]

            orig_text = teacher_tokenizer.decode(
                orig_teacher_ids,
                skip_special_tokens=True,
            )

            teacher_logp = self.original_group_teacher_logprob_from_logits(
                tea_per_step_logits=tea_per_step_logits,
                tea_input_ids=tea_input_ids,
                t_group=t_group,
            )

            if (
                len(orig_text.strip()) > 0
                and teacher_logp is not None
            ):
                student_ids = student_tokenizer.encode(
                    orig_text,
                    add_special_tokens=False,
                )

                if len(student_ids) > 0:
                    candidates.insert(0, {
                        "text": orig_text,
                        "teacher_ids": torch.tensor(
                            orig_teacher_ids,
                            device=tea_input_ids.device,
                            dtype=tea_input_ids.dtype,
                        ),
                        "student_ids": torch.tensor(
                            student_ids,
                            device=stu_input_ids.device,
                            dtype=stu_input_ids.dtype,
                        ),
                        "teacher_logp": teacher_logp,
                        "source": "original_group",
                    })

            unique_candidates = []
            seen = set()
            for cand in candidates:
                key = cand["text"].strip()
                if key in seen:
                    continue
                seen.add(key)
                unique_candidates.append(cand)

            candidates = unique_candidates

            if len(candidates) < 2:
                continue

            valid_candidates = []
            teacher_logps = []
            student_logps = []

            for cand in candidates:
                if "teacher_logp" not in cand:
                    continue

                if self.is_bad_candidate_text(cand["text"]):
                    continue

                teacher_logp = cand["teacher_logp"]

                if not torch.isfinite(teacher_logp):
                    continue

                student_logp = self.candidate_logprob(
                    student_model,
                    student_prefix_ids,
                    cand["student_ids"],
                )

                if not torch.isfinite(student_logp):
                    continue

                valid_candidates.append(cand)
                teacher_logps.append(teacher_logp)
                student_logps.append(student_logp)

            if len(valid_candidates) < 2:
                continue

            candidates = valid_candidates

            teacher_logps = torch.stack(teacher_logps)
            student_logps = torch.stack(student_logps)

            # 5. 在 candidate set 内归一化成局部分布
            teacher_log_q = F.log_softmax(
                teacher_logps / self.local_word_temp,
                dim=0,
            ).detach()

            teacher_q = teacher_log_q.exp()

            student_log_q = F.log_softmax(
                student_logps / self.local_word_temp,
                dim=0,
            )
            student_q = student_log_q.exp()

            # self.debug_print_sword_group(
            #     student_tokenizer=student_tokenizer,
            #     teacher_tokenizer=teacher_tokenizer,
            #     stu_input_ids=stu_input_ids,
            #     tea_input_ids=tea_input_ids,
            #     s_group=s_group,
            #     t_group=t_group,
            #     candidates=candidates,
            #     teacher_logps=teacher_logps,
            #     student_logps=student_logps,
            #     teacher_q=teacher_q,
            #     student_q=student_q,
            # )

            # 6. KL(q_T || q_S)
            loss_g = F.kl_div(
                student_log_q,
                teacher_q,
                reduction="sum",
            )

            local_losses.append(loss_g)

        if len(local_losses) == 0:
            return torch.tensor(
                0.0,
                device=stu_input_ids.device,
                dtype=torch.float32,
                requires_grad=True,
            )

        return torch.stack(local_losses).sum()

    def debug_print_sword_group(
        self,
        student_tokenizer,
        teacher_tokenizer,
        stu_input_ids,
        tea_input_ids,
        s_group,
        t_group,
        candidates,
        teacher_logps=None,
        student_logps=None,
        teacher_q=None,
        student_q=None,
    ):

        s_group_ids = [
            int(stu_input_ids[j + 1])
            for j in s_group
            if j + 1 < stu_input_ids.size(0)
        ]
        t_group_ids = [
            int(tea_input_ids[j + 1])
            for j in t_group
            if j + 1 < tea_input_ids.size(0)
        ]

        s_group_tokens = student_tokenizer.convert_ids_to_tokens(s_group_ids)
        t_group_tokens = teacher_tokenizer.convert_ids_to_tokens(t_group_ids)

        s_group_text = student_tokenizer.decode(
            s_group_ids,
            skip_special_tokens=True,
        )
        t_group_text = teacher_tokenizer.decode(
            t_group_ids,
            skip_special_tokens=True,
        )

        print("\n==================== SWORD DEBUG GROUP ====================")
        print(f"[Group index]")
        print(f"  Student group idx : {s_group}")
        print(f"  Teacher group idx : {t_group}")

        print("\n[1. Alignment group tokenization]")
        print(f"  Student group ids    : {s_group_ids}")
        print(f"  Student group tokens : {s_group_tokens}")
        print(f"  Student group text   : {repr(s_group_text)}")
        print(f"  Teacher group ids    : {t_group_ids}")
        print(f"  Teacher group tokens : {t_group_tokens}")
        print(f"  Teacher group text   : {repr(t_group_text)}")

        print("\n[2. Candidates and tokenizer views]")
        for ci, cand in enumerate(candidates):
            cand_text = cand["text"]

            cand_teacher_ids = cand.get("teacher_ids", None)
            cand_student_ids = cand.get("student_ids", None)

            if cand_teacher_ids is not None:
                cand_teacher_ids_list = [int(x) for x in cand_teacher_ids.detach().cpu().tolist()]
                cand_teacher_tokens = teacher_tokenizer.convert_ids_to_tokens(cand_teacher_ids_list)
            else:
                cand_teacher_ids_list = []
                cand_teacher_tokens = []

            if cand_student_ids is not None:
                cand_student_ids_list = [int(x) for x in cand_student_ids.detach().cpu().tolist()]
                cand_student_tokens = student_tokenizer.convert_ids_to_tokens(cand_student_ids_list)
            else:
                cand_student_ids_list = []
                cand_student_tokens = []

            print(f"\n  Candidate {ci} | source={cand.get('source', 'unknown')}")
            print(f"    text             : {repr(cand_text)}")
            print(f"    teacher ids      : {cand_teacher_ids_list}")
            print(f"    teacher tokens   : {cand_teacher_tokens}")
            print(f"    student ids      : {cand_student_ids_list}")
            print(f"    student tokens   : {cand_student_tokens}")

        if (
            teacher_logps is not None
            and student_logps is not None
            and teacher_q is not None
            and student_q is not None
        ):
            print("\n[3. Candidate distributions]")
            teacher_logps_cpu = teacher_logps.detach().float().cpu()
            student_logps_cpu = student_logps.detach().float().cpu()
            teacher_q_cpu = teacher_q.detach().float().cpu()
            student_q_cpu = student_q.detach().float().cpu()

            for ci, cand in enumerate(candidates):
                if ci >= teacher_logps_cpu.numel():
                    break

                print(f"\n  Candidate {ci} | {repr(cand['text'])}")
                print(f"    teacher_logp : {teacher_logps_cpu[ci].item():.6f}")
                print(f"    student_logp : {student_logps_cpu[ci].item():.6f}")
                print(f"    q_teacher    : {teacher_q_cpu[ci].item():.6f}")
                print(f"    q_student    : {student_q_cpu[ci].item():.6f}")

        print("===========================================================\n")

    def compute_hybrid_sedi_sword_loss(self, Q, model, teacher_model, outputs, teacher_outputs, inputs, output_data, distiller, log):
        target = output_data["label"]
        teacher_target = output_data[f"teacher_{distiller.teacher_model_type}_label"]
        student_logits = outputs.logits 
        student_tokenizer = distiller.student_tokenizer
        teacher_tokenizer = distiller.teacher_tokenizers[distiller.teacher_model_type]
        
        student_special_token = specialtokens[self.args.model_type]
        teacher_special_token = specialtokens[self.args.teacher_model_type]
        
        mask_id = -10000

        bsz = target.shape[0]
        aligned_tea_logits = []
        entropy_loss = 0
        
        local_word_loss = torch.tensor(
            0.0,
            device=student_logits.device,
            dtype=torch.float32,
        )

        for i in range(bsz):
            assert self.padding_id in target[i]
            stu_content_idx = torch.nonzero(target[i].ne(self.padding_id)).view(-1)
            stu_input_ids = inputs["input_ids"][i, stu_content_idx]
            text = student_tokenizer.decode(stu_input_ids[1:], skip_special_tokens=True)
            tea_content_idx = torch.nonzero(teacher_target[i].ne(self.padding_id)).view(-1)
            tea_input_ids = inputs[f"teacher_{distiller.teacher_model_type}_input_ids"][i, tea_content_idx]
            tea_per_step_logits = teacher_outputs.logits[i, tea_content_idx, :] 
            tea_text = teacher_tokenizer.decode(tea_input_ids[1:], skip_special_tokens=True)
            if len(text) > len(tea_text):
                text = text[:len(tea_text)]
            if len(tea_text) > len(text):
                text = text[:len(text)]
            
            alignment, student_id_len, teacher_id_len = align_tokenizers(text, student_tokenizer, teacher_tokenizer, stu_input_ids[1:], tea_input_ids[1:])
            if alignment is None or len(alignment) == 0:
                continue
            merged = merge_alignments_simple(alignment)
            if merged is None or len(merged) == 0:
                continue

            # self.debug_print_merged_groups(
            #     text,
            #     student_tokenizer,
            #     teacher_tokenizer,
            #     student_ids=stu_input_ids[1:].tolist(),
            #     teacher_ids=tea_input_ids[1:].tolist(),
            #     merged=merged,
            # )
            
            end_student_len = merged[-1][0][-1]+1
            end_teacher_len = merged[-1][1][-1]+1
            if end_student_len != stu_input_ids.size(0):
                if end_student_len < stu_input_ids.size(0):
                    stu_input_ids = stu_input_ids[:end_student_len+1]
                    tea_input_ids = tea_input_ids[:end_teacher_len+1]

            has_non_1to1 = any(
                not (len(s_group) == 1 and len(t_group) == 1)
                for s_group, t_group in merged
            )
            
            teacher_logits_projected = torch.matmul(tea_per_step_logits.to(Q.dtype), Q)  
            student_per_step_logit = student_logits[i, stu_content_idx[:end_student_len+1], :].to(Q.dtype)

            if has_non_1to1:
                local_word_loss_i = self.compute_m2m_local_word_kl_loss(
                    model,
                    teacher_model,
                    student_tokenizer,
                    teacher_tokenizer,
                    stu_input_ids,
                    tea_input_ids,
                    tea_per_step_logits,
                    merged,
                )
                local_word_loss = local_word_loss + local_word_loss_i
            
            aligned, tokenizer_aligned_output = sliding_window_align_onlyQ(self.args,self.K, mask_id, student_tokenizer, teacher_tokenizer, stu_input_ids[1:], tea_input_ids[1:], merged, student_per_step_logit, \
                tea_per_step_logits[1:].to(Q.dtype), teacher_logits_projected[1:].to(Q.dtype), teacher_special_token, student_special_token, tea_per_step_logits[0,:].unsqueeze(0))
            assert tokenizer_aligned_output.size(0) == aligned.size(0)
            next_token_ids_post = torch.argmax(aligned, dim=-1)
            tag = torch.ones_like(next_token_ids_post[:-1], dtype=torch.bool).to(next_token_ids_post.device)
            mismatch = next_token_ids_post[:-1] != stu_input_ids[1:]
            tag[mismatch] = False 
            one_hot_logits = F.one_hot(stu_input_ids[1:], num_classes=student_logits.shape[-1])
            one_hot_logits = (1 - one_hot_logits) * (-100000) + (one_hot_logits) * 100
            aligned[:-1][~tag] = one_hot_logits[~tag].to(aligned.dtype)
            transformed_stu_logit = student_per_step_logit * distiller.entropy_adapter.to(dtype=student_per_step_logit.dtype)
            aligned = aligned + transformed_stu_logit
            
            def entropy(logits):
                probs = torch.softmax(logits, dim=-1)
                log_probs = torch.log_softmax(logits, dim=-1)
                return -torch.sum(probs * log_probs, dim=-1)  # (s,)
            
            entropy_teacher = entropy(tokenizer_aligned_output.detach())
            entropy_aligned = entropy(aligned)

            one_to_one_pos = []
            for s_group, t_group in merged:
                if len(s_group) == 1 and len(t_group) == 1:
                    pos = s_group[0] + 1
                    if pos < aligned.shape[0]:
                        one_to_one_pos.append(pos)

            if len(one_to_one_pos) > 0:
                one_to_one_pos = torch.tensor(
                    one_to_one_pos,
                    device=aligned.device,
                    dtype=torch.long,
                )
                entropy_align_loss = torch.mean(
                    (entropy_aligned[one_to_one_pos] - entropy_teacher[one_to_one_pos]) ** 2
                )
                entropy_loss += entropy_align_loss
            
            aligned_tea_per_step_logits = student_logits[i].detach().clone()
            L = aligned.shape[0]

            if L > stu_content_idx.shape[0]:
                L = stu_content_idx.shape[0]

            aligned_tea_per_step_logits[
                stu_content_idx[:L]
            ] = aligned.to(aligned_tea_per_step_logits.dtype)

            m2m_local_pos = []
            for s_group, t_group in merged:
                if len(s_group) > 1 or len(t_group) > 1:
                    for s in s_group:
                        pos = s + 1  # because merged indices are based on stu_input_ids[1:]
                        if pos < L:
                            m2m_local_pos.append(pos)

            if len(m2m_local_pos) > 0:
                m2m_local_pos = torch.tensor(
                    m2m_local_pos,
                    device=student_logits.device,
                    dtype=torch.long,
                )

                aligned_tea_per_step_logits[
                    stu_content_idx[m2m_local_pos]
                ] = student_logits[
                    i, stu_content_idx[m2m_local_pos]
                ].detach().to(aligned_tea_per_step_logits.dtype)
                
            aligned_tea_logits.append(aligned_tea_per_step_logits)
            
        aligned_tea_logits = torch.stack(aligned_tea_logits, 0)

        kl_loss = self.compute_forward_kl_divergence(
            student_logits, 
            aligned_tea_logits, 
            output_data["label"],
            log=log
        )

        kd_loss = kl_loss + entropy_loss + local_word_loss

        log["kl_loss"] = kl_loss
        log["entropy_loss"] = entropy_loss
        log["local_word_loss"] = local_word_loss
        log["kd_loss"] = kd_loss

        return kd_loss, log

    