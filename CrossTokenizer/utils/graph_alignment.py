import numpy as np
import torch

def kstep_rw_features(A, k_list = (1,2,3)):
    n = A.shape[0]
    A = A.tocsr()
    deg = np.asarray(A.sum(axis=1)).reshape(-1) + 1e-8
    Dinv = 1.0 / deg
    P = A.multiply(Dinv[:,None])

    path = []
    for k in k_list:
        one = np.ones((n, 1), dtype=np.float32)
        for _ in range(k):
            one = P.dot(one)
        path.append(one)

    F_struc = np.concatenate(path, axis=1)
    F_struc = F_struc / (F_struc.max(axis=0, keepdims=True) + 1e-9)

    return torch.from_numpy(F_struc)

def knn_mask(S, k_row=6, k_col=6):
    nT, nS = S.shape
    mask = torch.zeros_like(S, dtype=torch.bool)

    row_topk = torch.topk(S, k=min(k_row, nS), dim=1, largest=True).indices
    mask.scatter_(1, row_topk, True)

    col_topk = torch.topk(S, k=min(k_col, nT), dim=0, largest=True).indices
    mask.scatter_(0, col_topk, True)
    return mask

def sinkhorn(logK, r=None, c=None, iters=60, eps=1e-9):
    nT, nS = logK.shape
    if r is None:
        r = torch.ones(nT, device=logK.device) / 1.0
    if c is None:
        c = torch.ones(nS, device=logK.device) / 1.0
    u = torch.zeros_like(r)
    v = torch.zeros_like(c)
    for _ in range(iters):
        u = torch.log(r + eps) - torch.logsumexp(logK + v[None, :], dim=1)
        v = torch.log(c + eps) - torch.logsumexp(logK + u[:, None], dim=0)
    T = torch.exp(logK + u[:, None] + v[None, :])
    return T

def align(AT, AS,  k_steps=(1,2,3), tau=0.5, k_row=6, k_col=6):

    StrucT = kstep_rw_features(AT, k_list=k_steps).float()
    StrucS = kstep_rw_features(AS, k_list=k_steps).float()

    StrucT = torch.nn.functional.normalize(StrucT, p=2, dim=1)
    StrucS = torch.nn.functional.normalize(StrucS, p=2, dim=1)
    S = StrucT @ StrucS.T
    S = S / tau

    mask = knn_mask(S, k_row=k_row, k_col=k_col)
    S_masked = S.masked_fill(~mask, float('-inf'))

    T = sinkhorn(S_masked, r=None, c=None, iters=60)
    return T