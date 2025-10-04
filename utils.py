import torch
from typing import List

def ctc_greedy_decode(log_probs: torch.Tensor, blank_id: int = 0) -> List[List[int]]:
    # log_probs: [T, B, V]
    T, B, V = log_probs.shape
    ids = log_probs.argmax(dim=-1)  # [T, B]
    hyps = []
    for b in range(B):
        prev = blank_id
        seq = []
        for t in range(T):
            i = ids[t, b].item()
            if i != blank_id and i != prev:
                seq.append(i)
            prev = i
        hyps.append(seq)
    return hyps

def wer(ref: str, hyp: str) -> float:
    r = ref.strip().lower().split()
    h = hyp.strip().lower().split()
    R, H = len(r), len(h)
    dp = [[0] * (H + 1) for _ in range(R + 1)]
    for i in range(R + 1):
        dp[i][0] = i
    for j in range(H + 1):
        dp[0][j] = j
    for i in range(1, R + 1):
        for j in range(1, H + 1):
            cost = 0 if r[i - 1] == h[j - 1] else 1
            dp[i][j] = min(dp[i - 1][j] + 1, dp[i][j - 1] + 1, dp[i - 1][j - 1] + cost)
    return dp[R][H] / max(1, R)


def cer(ref: str, hyp: str) -> float:
    """Character Error Rate = edit_distance(chars)/len(ref_chars)."""
    r = list(ref.strip().lower())
    h = list(hyp.strip().lower())
    R, H = len(r), len(h)
    dp = [[0]*(H+1) for _ in range(R+1)]
    for i in range(R+1): dp[i][0] = i
    for j in range(H+1): dp[0][j] = j
    for i in range(1, R+1):
        for j in range(1, H+1):
            cost = 0 if r[i-1] == h[j-1] else 1
            dp[i][j] = min(dp[i-1][j]+1, dp[i][j-1]+1, dp[i-1][j-1]+cost)
    return dp[R][H] / max(1, R)

def average(xs):
    return sum(xs) / max(1, len(xs))
