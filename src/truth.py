"""Fact check for candidate rewrites (plan note 02).

TODO:
- rule checks: no new numbers, banned words (instructions to the model, invented badges/ratings), length within +-20%
- LLM judge: any claim not in the product's facts table -> fail
"""


def check(candidate: dict, product: dict) -> tuple[bool, str]:
    raise NotImplementedError("TODO: truth check")
