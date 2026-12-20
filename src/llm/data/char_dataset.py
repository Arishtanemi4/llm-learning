# Build vocaluary from the dataset
# stoi and itos are used to convert between characters and their corresponding indices

import os
import json
import torch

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
    itos = {i: ch for i, ch in enumerate(unique_chars)}

    return stoi, itos


def encode(text: str, stoi: dict[str, int]) -> list[int]:
    return [stoi[ch] for ch in text]


def decode(indices: list[int], itos: dict[int, str]) -> str:
    return ''.join(itos[i] for i in indices)


def train_test_split(data: torch.Tensor, train_ration: float = 0.9):
    n = int(len(data) * train_ration)
    train_data = data[:n]
    test_data = data[n:]

    return train_data, test_data


def get_batch(train_data, block_size, batch_size, device) -> tuple[torch.Tensor, torch.Tensor]:
    # Randomly select starting indices for both batches
    ix = torch.randint(len(train_data) - block_size, (batch_size,))

    print(ix)

    # Create input and target batches by slicing the train_data tensor
    x = torch.stack([train_data[i:i + block_size] for i in ix]).to(device)

    # The target batch is created by shifting the input batch by one character to the right
    y = torch.stack([train_data[i + 1:i + block_size + 1] for i in ix]).to(device)

    return x, y


def main():
    stoi, itos = build_vocabulary(dir_path)
    print("stoi: ", stoi)
    print("itos: ", itos)

    with open(dir_path / "input.txt", "r", encoding="utf-8") as f:
        text = f.read()

    encoded_text = encode("To be or not to be?", stoi)
    print("Encoded Text: ", encoded_text)

    decoded_text = decode(encoded_text, itos)
    print("Decoded Text: ", decoded_text)

    # Encode Data into 1D torch long tensor array
    data = torch.tensor(encode(text, stoi), dtype=torch.long)
    print("Length of Data Tensor: ", len(data))
    print ("Data Tensor: ", data)

    # Train Test Split
    train_data, test_data = train_test_split(data)
    print("Length of Train Data: ", len(train_data))
    print("Percentage of Train Data: ", len(train_data) / len(data))
    print("Length of Test Data: ", len(test_data))
    print("Percentage of Test Data: ", len(test_data) / len(data))

    x, y = get_batch(train_data, block_size=8, batch_size=4, device="cuda")
    print("x: ", x)
    print("y: ", y)

    assert decode(encode(text[:500], stoi), itos) == text[:500]
    assert len(train_data) + len(test_data) == len(text)


if __name__ == "__main__":
    main()