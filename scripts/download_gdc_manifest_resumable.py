"""Download a GDC manifest with verified HTTPS, retry, resume, and MD5 checks.

This is a fallback for environments where the bundled GDC client cannot
complete its TLS handshake. Downloads are sequential by design so incomplete
files can be resumed safely on the next invocation.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
from pathlib import Path
import time

import requests


GDC_DATA_ENDPOINT = "https://api.gdc.cancer.gov/data"
CHUNK_SIZE = 8 * 1024 * 1024


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--out_dir", type=Path, required=True)
    parser.add_argument("--retries", type=int, default=8)
    parser.add_argument("--wait_seconds", type=float, default=8.0)
    parser.add_argument("--connect_timeout", type=float, default=30.0)
    parser.add_argument("--read_timeout", type=float, default=180.0)
    parser.add_argument(
        "--use_env_proxy",
        action="store_true",
        default=False,
        help="Use HTTP(S)_PROXY environment variables. Disabled by default to avoid a broken client proxy path.",
    )
    return parser.parse_args()


def load_manifest(path: Path) -> list[dict]:
    with path.open("r", newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle, delimiter="\t"))
    required = {"id", "filename", "md5", "size", "state"}
    if not rows or not required.issubset(rows[0]):
        raise ValueError(f"Invalid GDC manifest: {path}")
    return rows


def md5sum(path: Path) -> str:
    digest = hashlib.md5()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(CHUNK_SIZE), b""):
            digest.update(block)
    return digest.hexdigest()


def format_gb(byte_count: int) -> str:
    return f"{byte_count / (1024 ** 3):.2f} GB"


def download_file(session: requests.Session, entry: dict, out_dir: Path, args):
    target = out_dir / entry["filename"]
    expected_size = int(entry["size"])
    expected_md5 = entry["md5"].lower()
    if target.exists() and target.stat().st_size == expected_size:
        actual_md5 = md5sum(target)
        if actual_md5 == expected_md5:
            print(f"Verified existing: {target.name} ({format_gb(expected_size)})")
            return
        target.unlink()

    target.parent.mkdir(parents=True, exist_ok=True)
    for attempt in range(1, args.retries + 1):
        existing_size = target.stat().st_size if target.exists() else 0
        if existing_size > expected_size:
            target.unlink()
            existing_size = 0
        headers = {"Accept-Encoding": "identity"}
        if existing_size:
            headers["Range"] = f"bytes={existing_size}-"
        try:
            response = session.get(
                f"{GDC_DATA_ENDPOINT}/{entry['id']}",
                headers=headers,
                stream=True,
                timeout=(args.connect_timeout, args.read_timeout),
            )
            response.raise_for_status()
            append = existing_size > 0 and response.status_code == 206
            mode = "ab" if append else "wb"
            if existing_size and not append:
                print(f"Server ignored range request for {target.name}; restarting this file.")
            with target.open(mode) as handle:
                for chunk in response.iter_content(chunk_size=CHUNK_SIZE):
                    if chunk:
                        handle.write(chunk)
            response.close()
            actual_size = target.stat().st_size
            if actual_size != expected_size:
                raise IOError(f"Size mismatch after transfer: expected {expected_size}, found {actual_size}")
            actual_md5 = md5sum(target)
            if actual_md5 != expected_md5:
                raise IOError(f"MD5 mismatch for {target.name}: expected {expected_md5}, found {actual_md5}")
            print(f"Downloaded and verified: {target.name} ({format_gb(expected_size)})")
            return
        except (requests.RequestException, OSError, IOError) as error:
            current_size = target.stat().st_size if target.exists() else 0
            print(f"Attempt {attempt}/{args.retries} failed for {target.name} at {format_gb(current_size)}: {error}")
            if attempt == args.retries:
                raise
            time.sleep(args.wait_seconds * attempt)


def main():
    args = parse_args()
    rows = load_manifest(args.manifest)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    session = requests.Session()
    session.trust_env = args.use_env_proxy
    total_size = sum(int(row["size"]) for row in rows)
    print(f"Files: {len(rows)}; total: {format_gb(total_size)}")
    for index, row in enumerate(rows, start=1):
        print(f"[{index}/{len(rows)}] {row['filename']}")
        download_file(session, row, args.out_dir, args)
    print("All manifest files are present and MD5-verified.")


if __name__ == "__main__":
    main()
