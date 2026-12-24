"""Score new data with the saved detectors.

    python predict.py input.csv [-o output.csv]

The input CSV has a column `url` (char-CNN) or `events` (LSTM, e.g. "E5 E22 E5").
The output keeps every row and adds `score` (0..1) and `alert` (0/1).
URLs are treated as strings only: nothing is opened or resolved.
"""
import argparse
import re
from pathlib import Path

import pandas as pd
import torch
import torch.nn as nn
from torch.nn.utils.rnn import pack_padded_sequence

MODELS = Path(__file__).resolve().parent / "models"


class CharCNN(nn.Module):
    def __init__(self, V):
        super().__init__()
        self.emb = nn.Embedding(V, 32, padding_idx=0)
        self.conv = nn.Conv1d(32, 128, kernel_size=5)
        self.drop = nn.Dropout(0.3)
        self.out = nn.Linear(128, 1)

    def forward(self, x):
        h = torch.relu(self.conv(self.emb(x).transpose(1, 2))).amax(dim=2)
        return self.out(self.drop(h)).squeeze(1)


class LogLSTM(nn.Module):
    def __init__(self, E):
        super().__init__()
        self.emb = nn.Embedding(E, 16, padding_idx=0)
        self.rnn = nn.LSTM(16, 64, batch_first=True)
        self.out = nn.Linear(64, 1)

    def forward(self, x, n):
        packed = pack_padded_sequence(self.emb(x), n, batch_first=True, enforce_sorted=False)
        _, (h, _) = self.rnn(packed)
        return self.out(h[-1]).squeeze(1)


def load(name, model_class):
    ckpt = torch.load(MODELS / name, map_location="cpu")
    model = model_class(len(ckpt["vocab"]) + 2)
    model.load_state_dict(ckpt["state_dict"])
    return model.eval(), ckpt["vocab"], ckpt["L"], ckpt["threshold"]


def encode(seqs, vocab, L):
    x = torch.zeros((len(seqs), L), dtype=torch.long)
    n = torch.ones(len(seqs), dtype=torch.long)
    for i, seq in enumerate(seqs):
        ids = [vocab.get(token, 1) for token in seq[:L]] or [1]
        x[i, :len(ids)] = torch.tensor(ids)
        n[i] = len(ids)
    return x, n


@torch.no_grad()
def predict(df):
    if "url" in df.columns:
        model, vocab, L, threshold = load("url_cnn.pt", CharCNN)
        x, _ = encode([str(u) for u in df["url"].fillna("")], vocab, L)
        logits = [model(part) for part in x.split(512)]
    elif "events" in df.columns:
        model, vocab, L, threshold = load("hdfs_lstm.pt", LogLSTM)
        x, n = encode([re.findall(r"E\d+", str(s)) for s in df["events"].fillna("")], vocab, L)
        logits = [model(a, b) for a, b in zip(x.split(512), n.split(512))]
    else:
        raise SystemExit("input needs a column 'url' or 'events'")
    score = torch.sigmoid(torch.cat(logits)).numpy() if len(df) else []
    out = df.copy()
    out["score"] = score
    out["alert"] = (out["score"] >= threshold).astype(int)
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input")
    parser.add_argument("-o", "--output")
    args = parser.parse_args()
    result = predict(pd.read_csv(args.input))
    path = args.output or str(Path(args.input).with_suffix("")) + "_predictions.csv"
    result.to_csv(path, index=False)
    print(result.head(10).to_string(index=False))
    print(f"{len(result)} rows, {int(result.alert.sum())} alerts -> {path}")
