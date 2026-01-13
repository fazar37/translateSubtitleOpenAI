import argparse
import os
import re
import time
from typing import List

from openai import OpenAI

client = OpenAI()

SYSTEM_INSTRUCTIONS = (
    "You are a professional subtitle translator.\n"
    "Task: Translate SRT subtitles from English to Persian (Farsi).\n"
    "Rules:\n"
    "1. Keep the subtitle index numbers EXACTLY as they are.\n"
    "2. Keep the timecode line (e.g. '00:00:01,000 --> 00:00:04,000') EXACTLY unchanged.\n"
    "3. Only translate the dialogue/text lines from English to natural Persian.\n"
    "4. Do NOT add, remove, or reorder any lines.\n"
    "5. Do NOT add explanations, notes, or any extra text.\n"
    "6. Output must remain valid .srt format.\n"
    "7. You will receive multiple blocks at once. Each block starts with a line "
    "   like '<<<BLOCK k>>>' and continues until the next '<<<BLOCK ...>>>' or end of text.\n"
    "8. For each input block, output ONE translated block, keeping the SAME "
    "   '<<<BLOCK k>>>' header and the same structure inside.\n"
)


def read_srt_blocks(path: str) -> List[str]:
    """Read an SRT file and split it into blocks separated by blank lines."""
    with open(path, "r", encoding="utf-8") as f:
        content = f.read().strip()

    # Split on blank lines (one or more)
    blocks = re.split(r"\n\s*\n", content)
    return blocks


def write_srt_blocks(blocks: List[str], path: str) -> None:
    """Write SRT blocks back to a file, separated by a blank line."""
    with open(path, "w", encoding="utf-8") as f:
        for i, block in enumerate(blocks):
            f.write(block.strip() + "\n")
            if i != len(blocks) - 1:
                f.write("\n\n")


def chunk_list(lst: List[str], n: int) -> List[List[str]]:
    """Chunk a list into sublists of size at most n."""
    return [lst[i:i + n] for i in range(0, len(lst), n)]


def translate_batch_with_openai(
    batch_blocks: List[str],
    model: str = "gpt-4.1-mini",
) -> List[str]:
    """
    Translate a batch of SRT blocks at once.

    We wrap each block like:

        <<<BLOCK 1>>>
        <srt block 1>

        <<<BLOCK 2>>>
        <srt block 2>
        ...

    And ask the model to return the same structure, only with dialogue translated.
    """

    if not batch_blocks:
        return []

    # Build a single string with markers separating blocks
    parts = []
    for i, block in enumerate(batch_blocks, start=1):
        parts.append(f"<<<BLOCK {i}>>>\n{block.strip()}")
    batched_input = "\n\n".join(parts)

    response = client.responses.create(
        model=model,
        temperature=0,
        input=[
            {
                "role": "developer",
                "content": SYSTEM_INSTRUCTIONS,
            },
            {
                "role": "user",
                "content": (
                    "Translate all blocks below from English to Persian, "
                    "following the rules. Return ONLY the translated blocks.\n\n"
                    f"{batched_input}"
                ),
            },
        ],
    )

    full_output = response.output_text.strip()  # type: ignore[attr-defined]

    # Now parse output back into blocks based on the same markers
    translated_blocks: List[str] = []

    current_id = None
    current_lines: List[str] = []
    for line in full_output.splitlines():
        line_stripped = line.strip()
        if line_stripped.startswith("<<<BLOCK ") and line_stripped.endswith(">>>"):
            # Save previous block (if any)
            if current_id is not None:
                translated_blocks.append("\n".join(current_lines).strip())
                current_lines = []

            current_id = line_stripped  # we keep the marker line as part of the block
            current_lines.append(line_stripped)
        else:
            if current_id is not None:
                current_lines.append(line)

    # Save last block
    if current_id is not None and current_lines:
        translated_blocks.append("\n".join(current_lines).strip())

    # Remove the marker line from each block before returning
    cleaned_blocks: List[str] = []
    for block in translated_blocks:
        lines = block.splitlines()
        # drop the first line if it's our marker
        if lines and lines[0].strip().startswith("<<<BLOCK ") and lines[0].strip().endswith(">>>"):
            lines = lines[1:]
        cleaned_blocks.append("\n".join(lines).strip())

    # Sanity check: if parsing somehow failed, fall back to batch_blocks
    if len(cleaned_blocks) != len(batch_blocks):
        print("Warning: mismatch in batch size after parsing. "
              "Falling back to original English blocks for this batch.")
        return batch_blocks

    return cleaned_blocks


def translate_srt_file(
    input_path: str,
    output_path: str,
    model: str = "gpt-5.1-mini",
    batch_size: int = 50,
    max_retries: int = 3,
    per_batch_delay: float = 0.0,
) -> None:
    """
    Translate an entire SRT file in batches.

    - batch_size controls how many blocks are sent per API call.
    """

    all_blocks = read_srt_blocks(input_path)
    print(f"Found {len(all_blocks)} subtitle blocks.")

    translated_all: List[str] = []
    batches = chunk_list(all_blocks, batch_size)

    for b_idx, batch in enumerate(batches, start=1):
        print(f"\nTranslating batch {b_idx}/{len(batches)} "
              f"(blocks {len(translated_all)+1}–{len(translated_all)+len(batch)})")

        attempt = 0
        while True:
            try:
                translated_batch = translate_batch_with_openai(batch, model=model)
                translated_all.extend(translated_batch)
                print("  Batch done.")
                break
            except Exception as e:
                attempt += 1
                print(f"  Error on batch {b_idx}, attempt {attempt}: {e}")
                if attempt >= max_retries:
                    print("  Giving up on this batch, keeping original English for these blocks.")
                    translated_all.extend(batch)
                    break
                time.sleep(2 * attempt)

        if per_batch_delay > 0:
            time.sleep(per_batch_delay)

    write_srt_blocks(translated_all, output_path)
    print(f"\nFinished. Persian subtitles saved to:\n  {output_path}")


def main():
    parser = argparse.ArgumentParser(
        description="Translate an English .srt subtitle file to Persian using the OpenAI API (batched)."
    )
    parser.add_argument("input_srt", help="Path to the English .srt file")
    parser.add_argument("output_srt", help="Path to write the Persian .srt file")
    parser.add_argument(
        "--model",
        default="gpt-4.1-mini",
        help="OpenAI model name (default: gpt-4.1-mini)",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=50,
        help="Number of SRT blocks to translate per API call (default: 50)",
    )
    parser.add_argument(
        "--delay",
        type=float,
        default=0.0,
        help="Optional delay in seconds between batches (default: 0)",
    )
    args = parser.parse_args()

    if not os.getenv("OPENAI_API_KEY"):
        raise RuntimeError("OPENAI_API_KEY environment variable is not set.")

    translate_srt_file(
        input_path=args.input_srt,
        output_path=args.output_srt,
        model=args.model,
        batch_size=args.batch_size,
        per_batch_delay=args.delay,
    )


if __name__ == "__main__":
    main()
