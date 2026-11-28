"""Runs the whole pipeline in order.   python -m mp192.pipeline"""
from . import data_checks, findings, monitor, predict, retrain, train


def main():
    for step in (data_checks, train, monitor, retrain, predict, findings):
        print(f"\n===== {step.__name__} =====")
        step.main()


if __name__ == "__main__":
    main()
