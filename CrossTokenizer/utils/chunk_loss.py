import torch
import torch.nn.functional as F

def get_chunk_prob(logits, chunk, vocab_map):
    probs = F.softmax(logits, dim=-1)
    p = 1.0

    for pos, tok in enumerate(chunk):
        tok_id = vocab_map[tok]
        p *= probs[pos, tok_id].item()

    return p

def chunk_loss(teacher_logits, student_logits, t_chunks, s_chunks, vocab_map_T, vocab_map_S):
    teacher_probs, student_probs = [], []

    for t_chunk, s_chunk in zip(t_chunks, s_chunks):
        p_t = get_chunk_prob(teacher_logits, t_chunk, vocab_map_T)
        p_s = get_chunk_prob(student_logits, s_chunk, vocab_map_S)
        teacher_probs.append(p_t)
        student_probs.append(p_s)

    teacher_probs = torch.tensor(teacher_probs, dtype=torch.float32)
    student_probs = torch.tensor(student_probs, dtype=torch.float32)

    eps = 1e-12
    loss = (teacher_probs * (teacher_probs.add(eps).log() - student_probs.add(eps).log())).mean()

    return loss
