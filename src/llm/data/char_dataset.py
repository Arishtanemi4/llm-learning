# Build vocaluary from the dataset
# stoi and itos are used to convert between characters and their corresponding indices

import os
import json

from pathlib import Path

# Repo root is 3 folders up from src/llm/data/char_dataset.py
REPO_ROOT = Path(__file__).resolve().parents[3]
dir_path = REPO_ROOT / "data" / "tinyshakespeare"

def build_vocabulary(dir_path):
    input_file_path = os.path.join(dir_path, "input.txt")
    with open(input_file_path, "r", encoding="utf-8") as f:
        text = f.read()
    
    # Create a sorted list of unique characters in the text
    unique_chars = sorted(set(text))

    # Create a mapping from characters to indices (stoi) and indices to characters (itos)
    stoi = {ch: i for i, ch in enumerate(unique_chars)}
    print("stoi: ", stoi)
    itos = {i: ch for i, ch in enumerate(unique_chars)}
    print("itos: ", itos)

    return stoi, itos


def encode(text: str, stoi: dict[str, int]) -> list[int]:
    return [stoi[ch] for ch in text]


def decode(indices: list[int], itos: dict[int, str]) -> str:
    return ''.join(itos[i] for i in indices)


def main():
    stoi, itos = build_vocabulary(dir_path)

    with open(dir_path / "input.txt", "r", encoding="utf-8") as f:
        text = f.read()

    encoded_text = encode("To be or not to be?", stoi)
    print("Encoded Text: ", encoded_text)

    decoded_text = decode(encoded_text, itos)
    print("Decoded Text: ", decoded_text)


if __name__ == "__main__":
    main()