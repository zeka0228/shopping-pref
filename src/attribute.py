"""Stage 2: attribution map (plan note 04, experiment 2).

TODO:
- drop each of T's 6 sentences -> log-odds change per query (score_gemma.LocalScorer)
- replace with a neutral sentence of equal length (length control)
- swap with a competitor's same-type sentence
- add each unused fact from facts (attribute grid)
- output runs/attribution_*.jsonl and a type x query heatmap (plots.py)
"""


def log_odds(p: float, eps: float = 1e-6) -> float:
    import math
    p = min(max(p, eps), 1 - eps)
    return math.log(p / (1 - p))


def main():
    raise NotImplementedError("TODO: stage 2")


if __name__ == "__main__":
    main()
