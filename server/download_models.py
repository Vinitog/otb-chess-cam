#!/usr/bin/env python3
"""Download and SHA-256 verify pretrained neural chess vision models into server/models/.

Usage:
    python server/download_models.py --list
    python server/download_models.py --model chessq-lite
    python server/download_models.py --model chesscam-mobilenetv4-v5
    python server/download_models.py --model all
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import hashlib
from pathlib import Path
import sys
import urllib.error
import urllib.parse
import urllib.request


class _HttpsOnlyRedirectHandler(urllib.request.HTTPRedirectHandler):
    """Reject any HTTP redirect that leaves https:// (prevents downgrade or file:// SSRF)."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):  # type: ignore[override]
        parsed = urllib.parse.urlparse(newurl)
        if parsed.scheme.lower() != "https":
            raise urllib.error.URLError(
                f"Blocked non-HTTPS redirect to {parsed.scheme or 'unknown'}:// URL"
            )
        return super().redirect_request(req, fp, code, msg, headers, newurl)


@dataclass(frozen=True)
class ModelArtifact:
    key: str
    filename: str
    url: str
    sha256: str
    size_mb: float
    runtime: str
    license_name: str
    description: str


MODEL_CATALOG: dict[str, ModelArtifact] = {
    "chessq-lite": ModelArtifact(
        key="chessq-lite",
        filename="cq-nano-384-v6-onnx-int8-r1.onnx",
        url=(
            "https://huggingface.co/joelseytre/chessq-lite/resolve/"
            "e0eb22a7f59040f60af1d09f7036c26c4bd0911d/cq-nano-384-v6-onnx-int8-r1.onnx"
        ),
        sha256="e6633a41da9b4b8ba90abc21a43d860f05b7c232471d164a932cb92d383e86b0",
        size_mb=12.2,
        runtime="onnxruntime",
        license_name="PolyForm-Noncommercial-1.0.0",
        description=(
            "MobileNetV4-Conv-M INT8 ONNX square-query model (384x384 NCHW ImageNet -> 64x13 logits)."
        ),
    ),
    "chesscam-mobilenetv4-v5": ModelArtifact(
        key="chesscam-mobilenetv4-v5",
        filename="chesscam-mobilenetv4-320-v5-cal-fp16.tflite",
        url=(
            "https://huggingface.co/PBatch23888/chesscam-mobilenetv4/resolve/"
            "32f77664af84a98363d0b6e9988ebb3535fe59c2/chesscam-mobilenetv4-320-v5-cal-fp16.tflite"
        ),
        sha256="3cff3a3fb69d2143551b17987d9cfbed1716346e3dc3cbd4973644010e9adf3d",
        size_mb=21.8,
        runtime="ai-edge-litert",
        license_name="MIT",
        description=(
            "DINOv3-distilled MobileNetV4 v5 calibrated FP16 LiteRT model "
            "(320x320x4 uint8 RGBA -> 64x13 calibrated probs + 64x3 square centers)."
        ),
    ),
    "chesscam-mobilenetv4-v4": ModelArtifact(
        key="chesscam-mobilenetv4-v4",
        filename="chesscam-mobilenetv4-320-v4-cal-fp16.tflite",
        url=(
            "https://huggingface.co/PBatch23888/chesscam-mobilenetv4/resolve/"
            "4bb817234eef6fcfda2badce469cde5ba8b8f709/chesscam-mobilenetv4-320-v4-cal-fp16.tflite"
        ),
        sha256="8126fcd7b932ec2cb39d245963919c799e150344234130f801c848a93401ad2e",
        size_mb=21.8,
        runtime="ai-edge-litert",
        license_name="MIT",
        description="MobileNetV4 v4 calibrated FP16 LiteRT model (320x320x4 uint8 RGBA).",
    ),
}

DEFAULT_DEST_DIR = Path(__file__).resolve().parent / "models"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _build_https_opener() -> urllib.request.OpenerDirector:
    return urllib.request.build_opener(_HttpsOnlyRedirectHandler)


def download_artifact(
    artifact: ModelArtifact,
    dest_dir: Path,
    *,
    force: bool = False,
    verify: bool = True,
) -> Path:
    parsed_url = urllib.parse.urlparse(artifact.url)
    if parsed_url.scheme.lower() != "https":
        raise ValueError(f"Refusing non-HTTPS artifact URL: {artifact.url!r}")

    dest_dir.mkdir(parents=True, exist_ok=True)
    target = dest_dir / artifact.filename
    if target.is_file() and not force:
        if not verify or sha256_file(target) == artifact.sha256:
            print(f"[skip] {artifact.filename} already exists and matches SHA-256.")
            return target
        print(f"[warn] Existing {artifact.filename} checksum mismatch; re-downloading...")

    max_bytes = int(max(artifact.size_mb * 2.0, 10.0) * 1024 * 1024)
    tmp_path = target.with_suffix(target.suffix + ".part")
    print(f"[download] {artifact.key} ({artifact.size_mb:.1f} MB) -> {target}")
    req = urllib.request.Request(
        artifact.url,
        headers={"User-Agent": "otb-chess-cam-server/0.1"},
    )
    opener = _build_https_opener()
    try:
        with opener.open(req, timeout=120) as resp, tmp_path.open("wb") as out:
            final_url = getattr(resp, "geturl", lambda: artifact.url)()
            if final_url and urllib.parse.urlparse(final_url).scheme.lower() != "https":
                raise RuntimeError(f"Blocked non-HTTPS final download URL: {final_url!r}")

            raw_len = resp.headers.get("Content-Length", "0") if getattr(resp, "headers", None) else "0"
            try:
                total = int(raw_len or 0)
            except ValueError:
                total = 0
            if total > max_bytes:
                raise RuntimeError(
                    f"Artifact Content-Length ({total} bytes) exceeds limit ({max_bytes} bytes)"
                )

            downloaded = 0
            while True:
                chunk = resp.read(256 * 1024)
                if not chunk:
                    break
                downloaded += len(chunk)
                if downloaded > max_bytes:
                    raise RuntimeError(
                        f"Download for {artifact.filename} exceeded maximum allowed size ({max_bytes} bytes)"
                    )
                out.write(chunk)
                if total > 0:
                    pct = downloaded * 100.0 / total
                    print(
                        f"\r  {downloaded / 1e6:.1f} / {total / 1e6:.1f} MB ({pct:.1f}%)",
                        end="",
                        flush=True,
                    )
        print()

        if verify:
            actual = sha256_file(tmp_path)
            if actual != artifact.sha256:
                raise RuntimeError(
                    f"SHA-256 verification failed for {artifact.filename}: "
                    f"expected {artifact.sha256}, got {actual}"
                )
            print(f"[ok] SHA-256 verified: {actual[:16]}...")

        tmp_path.replace(target)
        return target
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Download verified neural chess vision models for OTB Chess Cam server."
    )
    parser.add_argument("--list", action="store_true", help="List available models and exit.")
    parser.add_argument(
        "--model",
        default="chessq-lite",
        help="Model key to download ('all' downloads all models). Default: chessq-lite",
    )
    parser.add_argument(
        "--dest",
        type=Path,
        default=DEFAULT_DEST_DIR,
        help=f"Destination directory (default: {DEFAULT_DEST_DIR})",
    )
    parser.add_argument("--force", action="store_true", help="Re-download even if present.")
    parser.add_argument(
        "--skip-verify",
        action="store_true",
        help="Skip SHA-256 verification.",
    )
    args = parser.parse_args(argv)

    if args.list:
        print("Available neural CV models:")
        for art in MODEL_CATALOG.values():
            print(
                f"  - {art.key:26s} | {art.size_mb:5.1f} MB | {art.runtime:15s} | "
                f"{art.license_name}\n    file: {art.filename}\n    {art.description}"
            )
        return 0

    if args.model == "all":
        selected = list(MODEL_CATALOG.values())
    elif args.model in MODEL_CATALOG:
        selected = [MODEL_CATALOG[args.model]]
    else:
        print(
            f"Unknown model '{args.model}'. Valid options: {', '.join(MODEL_CATALOG)} or 'all'.",
            file=sys.stderr,
        )
        return 2

    for art in selected:
        download_artifact(
            art,
            args.dest,
            force=args.force,
            verify=not args.skip_verify,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
