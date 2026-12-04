"""Reproducibly download pinned raw starter data and UD Swedish-Talbanken sources."""

import hashlib
import json
import urllib.request
from pathlib import Path

STARTER_REPO = "nicher92/swedish_correctness_classifier"
STARTER_SHA = "a3f4f81b16694473f528975f20939e4ca586c88a"

TALBANKEN_REPO = "UniversalDependencies/UD_Swedish-Talbanken"
TALBANKEN_SHA = "0185ae1fb4728ae501bf2a329b958e6c6acb9c8d"

EXPECTED_SHA256 = {
    "data/raw/train.jsonl": "2117f48c2cc900e950c5898866ff4e74ee6995da8e00bd75d1fbbbac24ba53e0",
    "data/raw/test.jsonl": "b4831cf46c593c68a986ee3f7a5732a61acf5e8f09f6b21dfefc36d5986aea32",
    "data/raw/test_labels.jsonl": "c9c29002b0578fcb7e67bf7a94804e969e74cac5d1af48dc45f949d26777490a",
    "data/external/ud_swedish_talbanken/sv_talbanken-ud-train.conllu": "f8cce5c75380adf9521eff51374726bd341d24b6407ef4968b3c0c6d6947dcb3",
    "data/external/ud_swedish_talbanken/README.md": "75559eafa3a7fc4e55496ba52d164e39faa5709bc45c692b5e39dfc85ca49370",
    "data/external/ud_swedish_talbanken/LICENSE.txt": "55d116ac4f9bc34715c7823a5f5ca2e4c0cac4917db9e58a470a3d48033d261c",
}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest().lower()


def download(url: str, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    urllib.request.urlretrieve(url, dest)


def main():
    root = Path(__file__).resolve().parent.parent

    downloads = [
        (
            f"https://raw.githubusercontent.com/{STARTER_REPO}/{STARTER_SHA}/data/train.jsonl",
            "data/raw/train.jsonl",
        ),
        (
            f"https://raw.githubusercontent.com/{STARTER_REPO}/{STARTER_SHA}/data/test.jsonl",
            "data/raw/test.jsonl",
        ),
        (
            f"https://raw.githubusercontent.com/{STARTER_REPO}/{STARTER_SHA}/data/test_labels.jsonl",
            "data/raw/test_labels.jsonl",
        ),
        (
            f"https://raw.githubusercontent.com/{TALBANKEN_REPO}/{TALBANKEN_SHA}/sv_talbanken-ud-train.conllu",
            "data/external/ud_swedish_talbanken/sv_talbanken-ud-train.conllu",
        ),
        (
            f"https://raw.githubusercontent.com/{TALBANKEN_REPO}/{TALBANKEN_SHA}/README.md",
            "data/external/ud_swedish_talbanken/README.md",
        ),
        (
            f"https://raw.githubusercontent.com/{TALBANKEN_REPO}/{TALBANKEN_SHA}/LICENSE.txt",
            "data/external/ud_swedish_talbanken/LICENSE.txt",
        ),
    ]

    for url, rel in downloads:
        dest = root / rel
        if not dest.exists():
            print(f"Downloading {rel}...")
            download(url, dest)
        digest = sha256_file(dest)
        exp = EXPECTED_SHA256[rel]
        if digest != exp:
            raise ValueError(f"Checksum mismatch for {rel}: expected {exp}, got {digest}")
        print(f"Verified {rel}: sha256={digest}")

    prov = {
        "source": TALBANKEN_REPO,
        "repo_url": f"https://github.com/{TALBANKEN_REPO}",
        "pinned_commit_sha": TALBANKEN_SHA,
        "file_used": "sv_talbanken-ud-train.conllu",
        "license": "CC BY-SA 4.0",
        "original_corpus": "Talbanken (Einarsson, 1976; Teleman, 1974), Lund University; Swedish Treebank (Nivre & Megyesi, 2007)",
    }
    prov_path = root / "data" / "external" / "ud_swedish_talbanken" / "PROVENANCE.json"
    prov_path.write_text(json.dumps(prov, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
