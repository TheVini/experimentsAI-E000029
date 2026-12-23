from pathlib import Path
import urllib.request
import torch

DATA = Path(__file__).resolve().parents[1] / "data"
URL = "https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt"


def load(device):
    """Tiny Shakespeare, character level. 90% train / 5% validation / 5% test, contiguous split."""
    DATA.mkdir(exist_ok=True)
    f = DATA / "input.txt"
    if not f.exists():
        urllib.request.urlretrieve(URL, f)
    text = f.read_text(encoding="utf-8")
    chars = sorted(set(text))
    stoi = {c: i for i, c in enumerate(chars)}
    ids = torch.tensor([stoi[c] for c in text], dtype=torch.long)
    n = len(ids)
    a, b = int(0.9 * n), int(0.95 * n)
    return {"train": ids[:a].to(device), "val": ids[a:b].to(device), "test": ids[b:].to(device), "vocab": len(chars), "n_chars": n}
