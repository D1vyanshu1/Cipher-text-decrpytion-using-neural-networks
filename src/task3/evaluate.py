# src/task3/evaluate.py

import math
import Levenshtein
from rouge_score import rouge_scorer
from nltk.translate.bleu_score import sentence_bleu, SmoothingFunction


def compute_char_accuracy(predictions, targets):
    correct = total = 0
    for pred, target in zip(predictions, targets):
        for p, t in zip(pred, target):
            if p == t:
                correct += 1
            total += 1
        total += abs(len(pred) - len(target))
    return 100 * correct / max(total, 1)


def compute_word_accuracy(predictions, targets):
    correct = total = 0
    for pred, target in zip(predictions, targets):
        pw = pred.split()
        tw = target.split()
        for p, t in zip(pw, tw):
            if p == t:
                correct += 1
            total += 1
        total += abs(len(pw) - len(tw))
    return 100 * correct / max(total, 1)


def compute_levenshtein(predictions, targets):
    distances = [Levenshtein.distance(p, t) for p, t in zip(predictions, targets)]
    return sum(distances) / max(len(distances), 1)


def compute_rouge(predictions, targets):
    scorer  = rouge_scorer.RougeScorer(['rouge1', 'rouge2', 'rougeL'], use_stemmer=False)
    r1 = r2 = rl = 0.0
    for pred, target in zip(predictions, targets):
        scores = scorer.score(target, pred)
        r1    += scores['rouge1'].fmeasure
        r2    += scores['rouge2'].fmeasure
        rl    += scores['rougeL'].fmeasure
    n = max(len(predictions), 1)
    return {"rouge1": r1/n, "rouge2": r2/n, "rougeL": rl/n}


def compute_bleu(predictions, targets):
    smoothie = SmoothingFunction().method1
    scores   = []
    for pred, target in zip(predictions, targets):
        ref  = [target.split()]
        hyp  = pred.split()
        if len(hyp) == 0:
            scores.append(0.0)
            continue
        score = sentence_bleu(ref, hyp, smoothing_function=smoothie)
        scores.append(score)
    return sum(scores) / max(len(scores), 1)


def compute_all_metrics(predictions, targets):
    rouge  = compute_rouge(predictions, targets)
    return {
        "char_accuracy"       : round(compute_char_accuracy(predictions, targets), 4),
        "word_accuracy"       : round(compute_word_accuracy(predictions, targets), 4),
        "levenshtein_distance": round(compute_levenshtein(predictions, targets), 4),
        "bleu"                : round(compute_bleu(predictions, targets), 4),
        "rouge1"              : round(rouge["rouge1"], 4),
        "rouge2"              : round(rouge["rouge2"], 4),
        "rougeL"              : round(rouge["rougeL"], 4),
    }


def print_metrics(metrics, title="Results"):
    print(f"\n  {title}")
    print(f"  {'─'*45}")
    print(f"  Char Accuracy        : {metrics['char_accuracy']:.4f}%")
    print(f"  Word Accuracy        : {metrics['word_accuracy']:.4f}%")
    print(f"  Levenshtein Distance : {metrics['levenshtein_distance']:.4f}")
    print(f"  BLEU Score           : {metrics['bleu']:.4f}")
    print(f"  ROUGE-1              : {metrics['rouge1']:.4f}")
    print(f"  ROUGE-2              : {metrics['rouge2']:.4f}")
    print(f"  ROUGE-L              : {metrics['rougeL']:.4f}")