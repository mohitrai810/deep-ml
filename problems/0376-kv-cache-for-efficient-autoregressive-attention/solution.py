import torch
import math
def kv_cache_attention_step(x_new: torch.Tensor, W_Q: torch.Tensor, W_K: torch.Tensor, W_V: torch.Tensor, cache: tuple) -> tuple:
    """
    Perform a single attention step with KV caching.
    
    Args:
        x_new: New token embedding, shape (d_model,)
        W_Q: Query projection matrix, shape (d_model, d_k)
        W_K: Key projection matrix, shape (d_model, d_k)
        W_V: Value projection matrix, shape (d_model, d_v)
        cache: Tuple (K_cache, V_cache) of tensors or None if first step
    
    Returns:
        Tuple (output, updated_cache) where output is shape (d_v,)
        and updated_cache is (K_new, V_new)
    """
    k = x_new @ W_K
    q = x_new @ W_Q
    v = x_new @ W_V

    k_row = k.unsqueeze(0)
    v_row = v.unsqueeze(0)


    if not cache:
        k_new = k_row
        v_new = v_row
    else:
        k_cache,v_cache = cache
        k_new = torch.cat([k_cache,k_row],dim=0)
        v_new = torch.cat([v_cache,v_row],dim=0)
    
    d_k = q.size(0)
    score = k_new @ q / math.sqrt(d_k)
    weight = torch.softmax(score,dim=0)
    output = weight @ v_new
    return output,(k_new,v_new)