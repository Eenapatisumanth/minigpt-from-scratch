"""Download the Tiny Shakespeare corpus (~1MB, public domain) to data/input.txt."""
import urllib.request
from pathlib import Path

URL = "https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt"

if __name__ == "__main__":
    out = Path("data/input.txt")
    out.parent.mkdir(exist_ok=True)
    urllib.request.urlretrieve(URL, out)
    print(f"Saved {out.stat().st_size:,} bytes to {out}")
