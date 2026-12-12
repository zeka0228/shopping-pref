"""Stage 3: search loop (plan note 02).

TODO per generation:
1. proposer LLM (Claude, via ANTHROPIC_API_KEY) returns 8 rewrites of T's sentences as JSON
2. truth.check() filters them
3. quick score with Gemma: train queries x 4 rotations (24 passes)
4. keep top 4 as parents; save every passing candidate to data/variants/
Run 6-8 generations. Never use heldout queries here.
"""


def main():
    raise NotImplementedError("TODO: stage 3")


if __name__ == "__main__":
    main()
