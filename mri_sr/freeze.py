"""Fingerprint trained artifacts and a complete protocol before final testing."""

import argparse
from hashlib import sha256
import json
from pathlib import Path


def digest(path):
    with path.open("rb") as stream:
        hash_ = sha256()
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            hash_.update(chunk)
        return hash_.hexdigest()


def artifacts(protocol):
    categories = ("models", "policies")
    return set(path for group in categories for path in protocol[group].values())


def freeze(protocol_file, root, output):
    protocol = json.loads(protocol_file.read_text(encoding="utf-8"))
    fields = {"mode", "models", "policies", "methods", "primary_comparisons", "seed", "price", "small_mac"}
    if not fields.issubset(protocol) or protocol["mode"] not in ("main", "fallback"):
        raise ValueError("Testing protocol is incomplete.")
    names = set(protocol["methods"])
    if any(not set(pair).issubset(names) or len(pair) != 2 for pair in protocol["primary_comparisons"]):
        raise ValueError("Each predeclared comparison must use two specified methods.")
    files = {name: digest(root / name) for name in sorted(artifacts(protocol))}
    frozen = {"protocol": protocol, "sha256": files}
    with output.open("x", encoding="utf-8") as stream:
        json.dump(frozen, stream, indent=2, allow_nan=False)
        stream.write("\n")


def load(path, root):
    frozen = json.loads(path.read_text(encoding="utf-8"))
    if set(frozen["sha256"]) != artifacts(frozen["protocol"]):
        raise ValueError("Frozen set of files does not match the protocol.")
    for name, expected in frozen["sha256"].items():
        if digest(root / name) != expected:
            raise ValueError(f"Frozen fingerprint does not match {name}.")
    return frozen["protocol"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    freeze(args.protocol, args.root, args.output)


if __name__ == "__main__":
    main()
