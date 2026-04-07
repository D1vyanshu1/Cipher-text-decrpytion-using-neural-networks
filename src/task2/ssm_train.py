import sys


def main(config_path: str, mode: str = "evaluate"):
    mode = (mode or "evaluate").lower()
    if mode not in {"train", "evaluate", "both"}:
        raise ValueError(f"Unsupported mode: {mode}")

    if mode in {"train", "both"}:
        from src.task2.train_ssm import main as train_main
        print("Running Task2 SSM train mode...")
        train_main(config_path)

    if mode in {"evaluate", "both"}:
        from src.task2.eval_ssm import main as eval_main
        print("Running Task2 SSM evaluate mode (local first, then Hugging Face fallback if needed)...")
        eval_main(config_path=config_path, load_from="local")


if __name__ == "__main__":
    config_path = sys.argv[1] if len(sys.argv) > 1 else "config/task2/ssm.yaml"
    mode = sys.argv[2] if len(sys.argv) > 2 else "evaluate"
    main(config_path, mode)
