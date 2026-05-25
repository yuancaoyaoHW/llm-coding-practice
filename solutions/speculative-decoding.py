import torch

def speculative_decode(target_probs, draft_probs, draft_tokens):
    # target/draft_probs: (K, vocab); draft_tokens: (K,)
    accepted = []
    for i, t in enumerate(draft_tokens):
        p_t = target_probs[i, t].item()
        p_d = draft_probs[i, t].item()
        if p_t >= p_d:
            accepted.append(int(t.item()))
        else:
            ratio = p_t / max(p_d, 1e-9)
            if torch.rand(1).item() < ratio:
                accepted.append(int(t.item()))
            else:
                # 拒绝：从 (p_target - p_draft).clamp(min=0) 归一化分布采样一个新 token
                resid = (target_probs[i] - draft_probs[i]).clamp(min=0)
                resid = resid / (resid.sum() + 1e-9)
                new_tok = torch.multinomial(resid, 1).item()
                accepted.append(int(new_tok))
                break
    return accepted
