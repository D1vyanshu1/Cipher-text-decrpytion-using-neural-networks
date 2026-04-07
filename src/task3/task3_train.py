import sys


def main(config_path: str, mode: str = "evaluate"):
    mode = (mode or "evaluate").lower()
    if mode not in {"train", "evaluate", "both"}:
        raise ValueError(f"Unsupported mode: {mode}")

    from src.task3.run_experiments import main as run_main

    print(f"Running Task3 pipeline in {mode} mode...")
    run_main(config_path)


if __name__ == "__main__":
    config_path = sys.argv[1] if len(sys.argv) > 1 else "config/task3/task3.yaml"
    mode = sys.argv[2] if len(sys.argv) > 2 else "evaluate"
    main(config_path, mode)