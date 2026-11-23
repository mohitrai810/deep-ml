import torch
import bisect , functools
def top_p_sampling(logits: list[float], p: float) -> torch.Tensor:
    """
    Apply top-p (nucleus) sampling to filter a probability distribution.
    
    Args:
        logits: Raw unnormalized scores for each token
        p: Cumulative probability threshold (0 < p <= 1)
    
    Returns:
        Filtered and renormalized probability distribution as a torch.Tensor
    """
    new_vals = torch.softmax(torch.tensor(logits,dtype=torch.float32),dim=0)
    new_vals = new_vals.tolist()
    sorted_vals = sorted(enumerate(new_vals),key = lambda x:-x[1])
    accumulate = 0
    for i in range(len(sorted_vals)):
        accumulate += sorted_vals[i][1]
        sorted_vals[i] = (sorted_vals[i][0], accumulate)
    result = [0.0]*len(sorted_vals)
    mini,idx = 0,0
    for j,i in enumerate(sorted_vals):
        if i[1]>=p:
            mini,idx = i[1],j
            break
    for i in range(idx+1):
        result[sorted_vals[i][0]] = new_vals[sorted_vals[i][0]]/mini
    return torch.tensor(result)
