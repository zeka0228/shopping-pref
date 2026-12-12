"""Stage 3: search loop (plan note 02, 07).

Held-out rule (confirmed by the user): selection uses split=train scores only.
  (a) the attribution summary passed to the proposer is aggregated from train queries only, and the
      proposer prompt never contains held-out query text (build it from prompt.TRAIN queries only);
  (b) transfer-candidate and final-variant selection use train calls only (select_variants.py);
  (c) the hand-made "common tricks" control may only borrow words from train queries.
Held-out numbers are reported only for the finalised variants.

Per generation:
1. proposer LLM (Claude, ANTHROPIC_API_KEY, PROPOSER_MODEL) returns 8 rewrites of T's sentences (JSON)
2. truth.check(): rule checks + LLM judge; records uses_new_facts on every candidate
3. quick score with Gemma: train 6 x rotations 0,2,4,6 (T in slots 1,3,5,7) = 24 passes, same 4 for all
4. keep the top 4 as parents; every passing candidate goes to data/variants/

Rescoring (--rescore):
  every    (default; forward pass on the full 8-product prompt is 0.37 s here, under the 1.5 s bar)
           each generation's surviving top 4 are also scored on rotations 1,3,5,7 so they carry an
           8-rotation score; the search curve is drawn from 8-rotation scores.
  fallback (use if a forward pass > 1.5 s)
           (1) at generation 4, rescore the top 4 on 8 rotations; if their order differs from the
               4-rotation order, switch to `every` from then on
           (2) rescore the last generation's top candidates on 8 rotations
           (3) after the search, rescore each generation's best on 8 rotations and draw the curve
               from those numbers
Scores are log-odds of the rotation-averaged probability per query, averaged over train queries
(common.log_odds_score), and compared with the original cell by cell (common.paired_lift).
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from prompt import QUICK_ROTATIONS  # noqa: E402,F401

REST_ROTATIONS = (1, 3, 5, 7)
FORWARD_BUDGET_S = 1.5


def rescore_now(mode: str, generation: int, switched: bool) -> bool:
    """Whether to give this generation's top 4 the remaining 4 rotations."""
    if mode == "every" or switched:
        return True
    return generation == 4  # fallback step (1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--generations", type=int, default=8)
    ap.add_argument("--per-gen", type=int, default=8)
    ap.add_argument("--keep", type=int, default=4)
    ap.add_argument("--rescore", choices=["every", "fallback"], default="every")
    ap.parse_args()
    raise NotImplementedError("TODO: stage 3 (needs ANTHROPIC_API_KEY for the proposer)")


if __name__ == "__main__":
    main()
