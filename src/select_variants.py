"""Stage 5: pick universal / Nano-specialised / compromise variants and draw the Pareto curve.
(Named select_variants.py, not select.py, so it does not shadow the stdlib `select` module.)

TODO:
- universal: lift >= 0 on every model, max mean lift
- nano: max Nano lift
- compromise: max 0.6*nano + 0.4*mean(others), others >= 0
- Pareto frontier: x = mean lift of non-Nano models, y = Nano lift
"""


def main():
    raise NotImplementedError("TODO: stage 5")


if __name__ == "__main__":
    main()
