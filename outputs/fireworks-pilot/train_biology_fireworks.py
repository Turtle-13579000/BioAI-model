"""Check the biology SFT inputs, or submit a paid Fireworks training job with --start."""
import argparse
import json
import os
from pathlib import Path

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--start", action="store_true")
    parser.add_argument("--dataset", type=Path, default=Path(__file__).with_name("biology9700-fireworks-sft.jsonl"))
    args = parser.parse_args()
    dataset = args.dataset.resolve()
    with dataset.open(encoding="utf-8") as stream:
        count = sum(bool(json.loads(line)["messages"]) for line in stream if line.strip())
    if count != 550:
        parser.error(f"Expected 550 chat records, found {count}.")

    settings = dict(
        serverless=True,
        log_path=str(dataset.parent / "fireworks-runs" / "biology9700-qwen36-pilot"),
        base_model="accounts/fireworks/models/qwen3p6-35b-a3b",
        tokenizer_model="Qwen/Qwen3.6-35B-A3B",
        dataset=str(dataset),
        output_model_id="biology9700-qwen36-pilot",
        epochs=1,
        learning_rate=1e-4,
        lora_rank=16,
        lora_alpha=32,
        batch_size=16,
        max_seq_len=4096,
    )
    print(json.dumps(settings, indent=2), flush=True)
    if not args.start:
        print("Local check complete. No training job submitted.")
        return
    if not os.getenv("FIREWORKS_API_KEY"):
        parser.error("Export FIREWORKS_API_KEY in this Terminal tab before starting.")
    import logging
    from training.recipes import sft_loop

    logging.basicConfig(level=logging.INFO)
    sft_loop.main(sft_loop.Config(**settings))

if __name__ == "__main__":
    main()
