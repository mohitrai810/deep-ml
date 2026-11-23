import torch

def mmlu_log_prob_score(log_probs: list, correct_answers: list) -> dict:
    """
    Compute MMLU-style log-probability scoring metrics using PyTorch.
    
    Args:
        log_probs: List of lists, where each inner list contains 
                   log-probabilities for each answer choice
        correct_answers: List of correct answer indices (0-indexed)
    
    Returns:
        Dictionary with 'accuracy', 'predictions', and 'avg_correct_prob'
    """
    d = dict()
    accuracy = 0
    predictions = []
    avg_correct_prob = 0.0
    for i, ch in enumerate(log_probs):
        res = ch.index(max(ch))
        if res == correct_answers[i]:
            accuracy += 1
        predictions.append(res)
    accuracy /= len(log_probs)
    for i, ch in enumerate(log_probs):
        probs = torch.softmax(torch.tensor(ch, dtype=torch.float32),dim=0)
        avg_correct_prob += probs[correct_answers[i]].item()
    avg_correct_prob = round(avg_correct_prob / len(log_probs), 4)
    d["accuracy"] = round(accuracy,4)
    d["predictions"] = predictions
    d["avg_correct_prob"] = avg_correct_prob
    return d
