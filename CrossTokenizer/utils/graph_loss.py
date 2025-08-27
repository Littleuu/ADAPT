import torch.nn.functional as F
import torch

def convert_logits(logits, token2id, vocmap, tau = 1.0):
    idx_list = [None] * len(token2id)
    for tok, local_id in token2id.items():
        global_id = vocmap[tok]
        idx_list[local_id] = global_id

    idx_tensor = torch.tensor(idx_list, dtype=torch.long)

    prob = F.softmax(logits / tau, dim=-1)
    prob_converted = prob.index_select(dim = 1, index = idx_tensor)

    prob_converted = prob_converted / prob_converted.sum(dim=1, keepdim=True).clamp_min(1e-9)
    return prob_converted

def distribute_loss(P, Q, T, tau = 1.0, eps = 1e-9):
    Q_aligned = T @ Q

    loss = (P * (P.add(eps).log() - Q_aligned.add(eps).log())).sum(dim=1).mean()
    return loss

def struc_loss(T, AT, AS, eps = 1e-9):
    recon = T @ AS @ T.transpose(0, 1)

    diff = AT - recon
    num = (diff ** 2).sum()
    denom = AT.pow(2).sum() + AS.pow(2).sum() + eps
    return num / denom

def graph_loss(teacher_logits, student_logits, AT, AS, vocmap_T, vocmap_S, token2id_T, token2id_S, T, tau = 1.0, eps = 1e-9, lambda_struc = 1.0):
    P = convert_logits(teacher_logits, token2id_T, vocmap_T, tau)
    Q = convert_logits(student_logits, token2id_S, vocmap_S, tau)

    dist_loss = distribute_loss(P, Q, T, tau, eps)
    struct_loss = struc_loss(T, AT, AS, eps)

    total_loss = dist_loss + lambda_struc * struct_loss
    return total_loss

