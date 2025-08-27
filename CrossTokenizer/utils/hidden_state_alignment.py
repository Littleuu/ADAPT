import torch
import torch.nn as nn
import torch.nn.functional as F

class Biprojector(nn.Module):
    def __init__(self, d_s, d_t):
        super().__init__()
        self.W = nn.Linear(d_s, d_t)
        self.V = nn.Linear(d_t, d_s)

    def forward(self, hs_layers, ht_layers, align_layers):
        losses = []
        for l_T, l_S in align_layers:
            h_t = ht_layers[l_T]
            h_s = hs_layers[l_S]

            h_s_proj = self.W(h_s)
            h_t_proj = self.V(h_t)

            min_len_st = min(h_t.size(0), h_s_proj.size(0))
            min_len_ts = min(h_s.size(0), h_t_proj.size(0))

            loss_s2t = F.mse_loss(h_s_proj[:min_len_st], h_t[:min_len_st], reduction="mean")
            loss_t2s = F.mse_loss(h_t_proj[:min_len_ts], h_s[:min_len_ts], reduction="mean")

            loss = torch.max(loss_s2t, loss_t2s)
            losses.append(loss)

        return torch.stack(losses).mean(), h_t_proj, h_s_proj