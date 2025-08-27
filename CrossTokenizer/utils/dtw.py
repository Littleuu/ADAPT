import numpy as np
import torch
import torch.nn.functional as F

def DTW(c):
    n,m = c.shape
    dp = np.full((n,m),np.inf,dtype = float)
    p = np.full((n,m,2),-1,dtype = int)

    #从三个位置i-1,j i,j-1 i-1,j-1得转移公式并记录路径
    dp[0][0] = c[0][0]
    for j in range(1,m):
        dp[0][j] = dp[0][j-1] + c[0][j]
        p[0][j] = (0,j-1)
    for i in range(1,n):
        dp[i][0] = dp[i-1][0] + c[i][0]
        p[i][0] = (i-1,0)

    for i in range(1,n):
        for j in range(1,m):
            opts = (dp[i-1][j], dp[i][j-1], dp[i-1][j-1])
            loss = 0
            k = int(np.argmin(opts))
            if k == 0:
                pi, pj = i-1, j
            elif k == 1:
                pi, pj = i, j-1
            else:
                pi, pj = i-1, j-1
            dp[i][j] = c[i][j] + opts[k]
            p[i][j] = (pi, pj)

    # 回溯找完整路径
    tmpx, tmpy = n - 1, m - 1
    path = [(tmpx, tmpy)]
    while True:
        px, py = p[tmpx][tmpy]
        if px == -1 and py == -1:
            break
        path.append((px, py))
        tmpx, tmpy = px, py
    path.reverse()

    return dp, path

def get_chunks(path):
    chunkt, chunks = [], []
    t_list, s_list = [], []

    for k in range(len(path)):
        i, j = path[k]
        if i not in t_list:  # 避免重复
            t_list.append(i)
        if j not in s_list:
            s_list.append(j)

        # 看下一步
        if k == len(path) - 1:  # 最后一个
            chunkt.append(t_list)
            chunks.append(s_list)
        else:
            i1, j1 = path[k+1]

            if (i1 - i == 1) and (j1 - j == 1):
                chunkt.append(t_list)
                chunks.append(s_list)
                t_list, s_list = [], []

    return chunkt, chunks

def min_edit_distance(t1: str,t2: str, lowercase: bool = True) -> float:
    if lowercase:
        t1 = t1.lower()
        t2 = t2.lower()
    n, m = len(t1), len(t2)
    if n == 0 and m == 0:
        return 0.0
    if n == 0 or m == 0:
        return 1.0

    dp = np.zeros((n+1,m+1), dtype = int)

    for i in range(n+1):
        dp[i][0] = i
    for j in range(1,m+1):
        dp[0][j] = j

    for i in range(1, n+1):
        c1 = t1[i-1]
        for j in range(1, m+1):
            c2 = t2[j-1]
            if c1 == c2:
                cost = 0
            else:
                cost = 1
            dp[i][j] = min(dp[i-1][j] + 1, dp[i][j-1] + 1, dp[i-1][j-1] + cost)

    dis = dp[n][m]
    # print(t1, t2, dis)
    return dis / max(n,m)


def build_cost_matrix(tokens_T, tokens_S, h_t, h_s_proj, h_t_proj, h_s, alpha = 1.0, beta = 1.0):
    n, m = len(tokens_T), len(tokens_S)
    C = np.zeros((n,m), dtype = float)

    for i, t1 in enumerate(tokens_T):
        for j, t2 in enumerate(tokens_S):
            edit_loss = min_edit_distance(t1, t2, lowercase=True)
            dis_st = torch.norm(h_t[i] - h_s_proj[j]).item()
            dis_ts = torch.norm(h_t[i] - h_t_proj[j]).item()
            hidden_loss = max(dis_st, dis_ts)

            C[i][j] = alpha * edit_loss + beta * hidden_loss
    return C

# if __name__ == '__main__':
#     sentence = "The dog misunderstand my sentence"
#
#     T_tokens = ["The", "dog", "mis", "under", "stand", "my", "sentence"]
#     S_tokens = ["The", "dog", "mis", "understand", "my", "sentence"]
#
#     C = build_cost_matrix(T_tokens, S_tokens)
#
#     dp, path = DTW(C)
#
#     t_chunks, s_chunks = get_chunks(path)
#
#     np.set_printoptions(precision=3, suppress=True)
#     print("=== Cost Matrix C (edit distance) ===")
#     print(C)
#     print("\nDTW total cost:", float(dp[-1, -1]))
#     print("DTW path length:", len(path))
#
#     print("\n=== Chunks (by indices & tokens) ===")
#     for k, (ti, sj) in enumerate(zip(t_chunks, s_chunks), start=1):
#         t_tokens = [T_tokens[i] for i in ti]
#         s_tokens = [S_tokens[j] for j in sj]
#         print(f"Chunk {k}:")
#         print("  T idx:", ti, " -> ", t_tokens)
#         print("  S idx:", sj, " -> ", s_tokens)
