"""Executa uma predicao para uma flor a partir de quatro medidas em cm."""

import argparse
from pathlib import Path

import joblib

ROOT = Path(__file__).resolve().parents[2]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("medidas", nargs=4, type=float, metavar=("SEPALA_COMP", "SEPALA_LARG", "PETALA_COMP", "PETALA_LARG"))
    parser.add_argument("--model", type=Path, default=ROOT / "models" / "iris_model.joblib")
    args = parser.parse_args()
    model = joblib.load(args.model)
    print(model.predict([args.medidas])[0])


if __name__ == "__main__":
    main()
