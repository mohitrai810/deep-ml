import torch


def mmlu_log_prob_score(log_probs: list, correct_answers: list) -> dict:
  if not log_probs:
    return {"accuracy": 0.0, "predictions": [], "avg_correct_prob": 0.0}

  lp = torch.tensor(log_probs, dtype=torch.float64)
  targets = torch.tensor(correct_answers, dtype=torch.long)

  predictions = torch.argmax(lp, dim=1)
  accuracy = (predictions == targets).to(torch.float64).mean().item()

  probs = torch.softmax(lp, dim=1)
  correct_probs = probs[torch.arange(targets.size(0)), targets]
  avg_correct_prob = correct_probs.mean().item()

  return {
      "accuracy": round(accuracy, 4),
      "predictions": predictions.tolist(),
      "avg_correct_prob": round(avg_correct_prob, 4),
  }
