import torch

def beam_search(model_fn, start_token, max_len, beam_width, eos_token):
    # model_fn(tokens) -> log-prob tensor over vocab（约定已是 log-prob，直接累加）
    beams = [([start_token], 0.0, False)]  # (tokens, log_prob, finished)
    for _ in range(max_len - 1):
        if all(b[2] for b in beams):
            break
        candidates = []
        for tokens, score, done in beams:
            if done:
                candidates.append((tokens, score, True))
                continue
            lp = model_fn(torch.tensor(tokens))
            if lp.dim() > 1:
                lp = lp[-1] if lp.size(0) > 1 else lp.squeeze(0)
            lp = lp.float()
            top_lp, top_idx = lp.topk(min(beam_width, lp.size(-1)))
            for v, idx in zip(top_lp.tolist(), top_idx.tolist()):
                new_tokens = tokens + [idx]
                candidates.append((new_tokens, score + v, idx == eos_token))
        candidates.sort(key=lambda x: x[1], reverse=True)
        beams = candidates[:beam_width]
    return sorted(beams, key=lambda x: x[1], reverse=True)[0][0]
