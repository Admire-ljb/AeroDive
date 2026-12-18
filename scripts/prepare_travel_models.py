"""Download and verify the frozen downstream weights. No MLLM weights are required."""
import argparse
import hashlib
from pathlib import Path
import subprocess

ROOT = Path(__file__).resolve().parents[1]
WEIGHTS = ROOT/"downloads"/"travel-weights"
TRAJ = "wangxiangyu0814/traveluav-traj-model"
DINO = "ShilongLiu/GroundingDINO"
BERT = "google-bert/bert-base-uncased"
FILES = [
    (TRAJ, "model_5.pth", "f8607cb31434adc7973688c23e14c9e1f440ea2c2980c297c2b1df2e4c29b425"),
    (DINO, "groundingdino_swint_ogc.pth", "3b3ca2563c77c69f651d7bd133e97139c186df06231157a64c507099c52bc799"),
    (BERT, "model.safetensors", "68d45e234eb4a928074dfd868cead0219ab85354cc53d20e772753c6bb9169d3"),
    (BERT, "config.json", "7160e1553ad2ca51d8c1cb066be533db31826e12d173824c1bb0cb1a4f187d20"),
    (BERT, "tokenizer_config.json", "a025160ef0431f1a392f6f050c1310f4c5d9fb6f275932dbccba73c4d214bf10"),
    (BERT, "tokenizer.json", "ce64fce797c24f68df90b40a3f74f579b336a493db14bd583fd520ea0d8c9a98"),
    (BERT, "vocab.txt", "07eced375cec144d27c900241f3e339478dec958f92fddbc551f295c992038a3"),
]


def verify(path, expected):
    digest = hashlib.sha256()
    with path.open("rb") as f:
        while block := f.read(4 << 20):
            digest.update(block)
    if digest.hexdigest() != expected:
        raise ValueError(f"unexpected SHA-256 for {path}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true", help="verify existing files offline")
    args = parser.parse_args()
    for repo, name, expected in FILES:
        dest = WEIGHTS/"bert-base-uncased"/name if repo == BERT else WEIGHTS/name
        if not dest.exists() and not args.check:
            dest.parent.mkdir(parents=True, exist_ok=True)
            partial = dest.with_suffix(dest.suffix+".partial")
            subprocess.run(["curl", "-fSL", "--retry", "4", "--continue-at", "-",
                            f"https://huggingface.co/{repo}/resolve/main/{name}",
                            "-o", str(partial)], check=True)
            verify(partial, expected)
            partial.replace(dest)
        else:
            verify(dest, expected)
        print("verified", dest)


if __name__ == "__main__":
    main()
