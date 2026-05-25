import math
from collections import Counter

def compute_bleu(candidate, reference, max_n=4):
    if len(candidate) == 0:
        return 0.0
    bp = math.exp(min(0, 1 - len(reference) / len(candidate)))
    log_p = 0.0
    for k in range(1, max_n + 1):
        if len(candidate) < k:
            return 0.0
        cand_ngrams = Counter(tuple(candidate[i:i+k]) for i in range(len(candidate) - k + 1))
        ref_ngrams = Counter(tuple(reference[i:i+k]) for i in range(len(reference) - k + 1))
        clipped = sum(min(cnt, ref_ngrams[ng]) for ng, cnt in cand_ngrams.items())
        total = sum(cand_ngrams.values())
        if clipped == 0 or total == 0:
            return 0.0  # 任一 k-gram 全无重叠 → BLEU = 0
        log_p += math.log(clipped / total)
    return bp * math.exp(log_p / max_n)
