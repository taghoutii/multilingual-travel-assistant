"""Download the pretrained models used at runtime into models/ (git-ignored).

    uv run python scripts/data/download_models.py                          # fastText language ID
    uv run --group ml python scripts/data/download_models.py --embeddings  # + embeddings model

The app also downloads both on first use; this script fetches them ahead of time. The fastText
file is skipped when already present and checked against `language_id.sha256`. The embeddings
model (at `embeddings_revision`) is cached by sentence-transformers under models/hf.
"""

from __future__ import annotations

import argparse
import sys

from travel_agent.core.config import get_settings
from travel_agent.gate.language_id import LID_URL, ensure_model, model_path


def download_language_id(force: bool = False) -> None:
    target = model_path()
    if target.exists() and not force:
        print(f"{target} already present")
        return
    print(f"downloading {LID_URL}")
    ensure_model(target, force=force)
    print(f"saved {target} ({target.stat().st_size / 1e6:.1f} MB, sha256 checked)")


def download_embeddings() -> None:
    from travel_agent.core.embeddings import load_embedder

    load_embedder()
    print(f"embeddings model ready: {get_settings().embeddings_model}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--embeddings", action="store_true", help="also fetch the embeddings model")
    parser.add_argument("--force", action="store_true", help="re-download the fastText model")
    args = parser.parse_args(argv)
    download_language_id(args.force)
    if args.embeddings:
        download_embeddings()
    return 0


if __name__ == "__main__":
    sys.exit(main())
