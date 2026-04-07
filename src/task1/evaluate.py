# src/task1/evaluate.py

import Levenshtein

def compute_char_accuracy(predictions: list[str], targets: list[str]) -> float:
    """
    Fraction of characters predicted correctly across all sentences.
    predictions : list of decoded strings
    targets     : list of ground truth strings
    """
    correct = 0
    total   = 0
    for pred, target in zip(predictions, targets):
        # compare character by character up to min length
        for p, t in zip(pred, target):
            if p == t:
                correct += 1
            total += 1
        # count extra chars in longer string as wrong
        total += abs(len(pred) - len(target))
    return correct / max(total, 1)


def compute_word_accuracy(predictions: list[str], targets: list[str]) -> float:
    """
    Fraction of words predicted correctly across all sentences.
    A word is correct only if it matches exactly.
    """
    correct = 0
    total   = 0
    for pred, target in zip(predictions, targets):
        pred_words   = pred.split(" ")
        target_words = target.split(" ")
        for pw, tw in zip(pred_words, target_words):
            if pw == tw:
                correct += 1
            total += 1
        total += abs(len(pred_words) - len(target_words))
    return correct / max(total, 1)


def compute_levenshtein(predictions: list[str], targets: list[str]) -> float:
    """
    Average Levenshtein (edit) distance between predicted and target strings.
    Lower is better.
    """
    distances = []
    for pred, target in zip(predictions, targets):
        distances.append(Levenshtein.distance(pred, target))
    return sum(distances) / max(len(distances), 1)


def compute_all_metrics(predictions: list[str], targets: list[str]) -> dict:
    """Compute all metrics at once and return as dict."""
    char_acc  = compute_char_accuracy(predictions, targets)
    word_acc  = compute_word_accuracy(predictions, targets)
    lev_dist  = compute_levenshtein(predictions, targets)

    metrics = {
        "char_accuracy"      : round(char_acc * 100, 4),   # percentage
        "word_accuracy"      : round(word_acc * 100, 4),   # percentage
        "levenshtein_distance": round(lev_dist, 4),         # lower is better
    }

    return metrics


def print_metrics(metrics: dict, title: str = "Evaluation Results"):
    print("=" * 50)
    print(f"  {title}")
    print("=" * 50)
    print(f"  Char Accuracy       : {metrics['char_accuracy']:.4f}%")
    print(f"  Word Accuracy       : {metrics['word_accuracy']:.4f}%")
    print(f"  Levenshtein Distance: {metrics['levenshtein_distance']:.4f}")
    print("=" * 50)