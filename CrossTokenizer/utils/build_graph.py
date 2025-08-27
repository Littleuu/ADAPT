import numpy as np
import torch
import torch.nn.functional as F

def compute_entropy(logits):
    probs = F.softmax(logits, dim=-1)
    log_probs = F.log_softmax(logits, dim=-1)
    entropy = -(probs * log_probs).sum(dim = -1)
    return entropy

def normalize_and_sigmoid(entropy, C = 1.0):
    entropy_norm = (entropy - entropy.min()) / (entropy.max() - entropy.min() + 1e-12)
    entropy_sigmoid = torch.sigmoid(entropy_norm)
    weights = entropy_sigmoid * C + C
    return weights

def build_graph_edges(logits, tokens, k, vocmap):
    L, V = logits.shape
    prob = F.softplus(logits)
    entropy = compute_entropy(logits)
    weights =  normalize_and_sigmoid(entropy)

    token_set = set(tokens)

    topk = torch.topk(prob, k, dim = -1)
    topk_val = topk.values
    topk_idx = topk.indices
    topk_rank = (topk_val.sum(-1, keepdim=True) + 1e-8)
    topk_val = topk_val / topk_rank

    for tokid in topk_idx.reshape(-1).tolist():
        token = vocmap[tokid]
        token_set.add(token)

    token_list = list(token_set)
    token2id = {tok: i for i, tok in enumerate(token_list)}

    # 顺序边
    seq_edges = []
    for i in range(1, L):
        u = token2id[tokens[i-1]]
        v = token2id[tokens[i]]
        w = weights[i] * weights[i-1]
        seq_edges.append((u, v, w))

    # 词表边
    logit_edges = []
    for t in range(L):
        u = token2id[tokens[t]]
        for j in range(k):
            logit_tokid = int(topk_idx[t,j].item())
            logit_tok = vocmap[logit_tokid]
            v = token2id[logit_tok]
            w = float(topk_val[t,j].item())
            logit_edges.append((u, v, w))

    return token2id, seq_edges, logit_edges

def build_adj(edges, num):
    A = np.zeros((num, num), dtype = np.float32)
    for u, v, w in edges:
        A[u][v] += w

    return A
