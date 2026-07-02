#!/usr/bin/env python3
"""Render Mermaid diagrams found in README.md into image files.

- Extracts ```mermaid code blocks from README.md
- Names outputs based on the nearest preceding section header
  - "System Architecture" -> frontend/assets/system_architecture.svg
  - "Usage Flow" -> frontend/assets/usage_flow.svg
  - Others -> frontend/assets/diagram_<N>.svg
- Renders via local mermaid-cli (preferred) with an npx fallback, then Kroki as a
  last resort

Usage:
  uv run render-diagrams
  python scripts/render_mermaid.py --format svg --force
"""

from __future__ import annotations

import argparse
import json
import re
import shutil
import subprocess
import sys
import tempfile
import urllib.request
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
README_PATH = PROJECT_ROOT / "README.md"
ASSETS_DIR = PROJECT_ROOT / "frontend" / "assets"

# Font stack that ensures emoji render correctly across engines.
EMOJI_FONT_STACK = (
    "system-ui, -apple-system, 'Segoe UI', Roboto, 'Helvetica Neue', Arial,"
    " 'Apple Color Emoji', 'Segoe UI Emoji', 'Noto Color Emoji', sans-serif"
)
THEME_CSS = (
    "svg { margin: 0 !important; padding: 0 !important; background: none !important; }"
    ".nodeLabel, .edgeLabel, .label, text, tspan {"
    f" font-family: {EMOJI_FONT_STACK} !important;"
    " }"
)

# Compact flowchart configuration to reduce excessive outer padding and vertical spacing.
FLOWCHART_COMPACT_CONFIG = {
    "diagramPadding": 0,  # legacy key still honored
    "padding": 0,  # some versions honor this
    "nodeSpacing": 30,
    "rankSpacing": 30,
    "spacingFactor": 0.8,
    "htmlLabels": True,
    "useMaxWidth": True,
}

SVG_TARGET_WIDTH = 1920  # px, for better fullscreen rendering (override via --svg-width)
SVG_FIT = "slice"  # preserveAspectRatio scaling behaviour: meet | slice | none


@dataclass
class MermaidBlock:
    title: str
    slug: str
    code: str
    index: int


def _build_mermaid_config_dict() -> dict:
    return {
        "theme": "default",
        "fontFamily": EMOJI_FONT_STACK,
        "themeCSS": THEME_CSS,
        "flowchart": FLOWCHART_COMPACT_CONFIG,
    }


def normalize_header_to_slug(header: str, fallback_index: int) -> tuple[str, str]:
    header_clean = header.strip().lstrip("#").strip()
    header_lower = header_clean.lower()
    if "system architecture" in header_lower:
        return ("System Architecture", "system_architecture")
    if "usage flow" in header_lower:
        return ("Usage Flow", "usage_flow")

    # Generic slug.
    slug = re.sub(r"[^a-z0-9]+", "_", header_lower)
    slug = slug.strip("_") or f"diagram_{fallback_index}"
    title = header_clean or f"Diagram {fallback_index}"
    return (title, slug)


def extract_mermaid_blocks(readme_path: Path) -> list[MermaidBlock]:
    text = readme_path.read_text(encoding="utf-8")
    lines = text.splitlines()

    blocks: list[MermaidBlock] = []
    current_header: str | None = None
    in_block = False
    block_lines: list[str] = []
    block_index = 0

    for line in lines:
        if line.startswith("## "):
            current_header = line

        if not in_block:
            if line.strip().startswith("```mermaid"):
                in_block = True
                block_lines = []
            continue

        # in_block
        if line.strip().startswith("```"):
            in_block = False
            block_index += 1
            title, slug = normalize_header_to_slug(current_header or "", block_index)
            blocks.append(
                MermaidBlock(title=title, slug=slug, code="\n".join(block_lines), index=block_index)
            )
            block_lines = []
        else:
            block_lines.append(line)

    return blocks


def render_with_kroki(
    mermaid_code: str, fmt: str = "png", kroki_url: str = "https://kroki.io"
) -> bytes:
    if fmt not in {"png", "svg"}:
        raise ValueError("Only png or svg formats are supported via Kroki")
    endpoint = f"{kroki_url.rstrip('/')}/mermaid/{fmt}"
    # Inject an init block if missing to enforce emoji-capable fonts and compact spacing.
    code = mermaid_code
    if not re.match(r"^\s*%%\{", code):
        cfg = _build_mermaid_config_dict()
        # Mermaid expects single-quoted JSON-ish; dump to JSON and swap quotes.
        cfg_json = json.dumps(cfg).replace('"', "'")
        init = f"%%{{init: {cfg_json} }}%%\n"
        code = init + code
    data = code.encode("utf-8")
    req = urllib.request.Request(
        url=endpoint,
        data=data,
        headers={"Content-Type": "text/plain; charset=utf-8"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=30) as resp:
        return resp.read()


def render_with_mmdc(
    mermaid_code: str, fmt: str = "png", width: int | None = None, height: int | None = None
) -> bytes:
    mmdc_path = shutil.which("mmdc")
    if not mmdc_path:
        raise FileNotFoundError("mmdc (mermaid-cli) is not installed or not in PATH")

    with tempfile.TemporaryDirectory() as tmpdir:
        tmpdir_path = Path(tmpdir)
        input_path = tmpdir_path / "diagram.mmd"
        output_path = tmpdir_path / f"diagram.{fmt}"
        config_path = tmpdir_path / "mermaid_config.json"
        input_path.write_text(mermaid_code, encoding="utf-8")
        config = _build_mermaid_config_dict()
        config_path.write_text(json.dumps(config), encoding="utf-8")

        cmd = [
            mmdc_path,
            "-i", str(input_path),
            "-o", str(output_path),
            "-b", "transparent",
            "-c", str(config_path),
        ]
        if width:
            cmd += ["-w", str(width)]
        if height:
            cmd += ["-H", str(height)]

        subprocess.run(cmd, check=True)
        return output_path.read_bytes()


def render_with_npx_mmdc(
    mermaid_code: str, fmt: str = "png", width: int | None = None, height: int | None = None
) -> bytes:
    npx_path = shutil.which("npx")
    if not npx_path:
        raise FileNotFoundError("npx not found; install Node.js to enable local rendering")

    with tempfile.TemporaryDirectory() as tmpdir:
        tmpdir_path = Path(tmpdir)
        input_path = tmpdir_path / "diagram.mmd"
        output_path = tmpdir_path / f"diagram.{fmt}"
        config_path = tmpdir_path / "mermaid_config.json"
        input_path.write_text(mermaid_code, encoding="utf-8")
        config = _build_mermaid_config_dict()
        config_path.write_text(json.dumps(config), encoding="utf-8")

        cmd = [
            npx_path,
            "-y",
            "@mermaid-js/mermaid-cli@latest",
            "-i", str(input_path),
            "-o", str(output_path),
            "-b", "transparent",
            "-c", str(config_path),
        ]
        if width:
            cmd += ["-w", str(width)]
        if height:
            cmd += ["-H", str(height)]

        subprocess.run(cmd, check=True)
        return output_path.read_bytes()


def ensure_assets_dir() -> None:
    ASSETS_DIR.mkdir(parents=True, exist_ok=True)


def write_output(
    slug: str,
    image_bytes: bytes,
    fmt: str,
    svg_target_width: int = SVG_TARGET_WIDTH,
    svg_fit: str = SVG_FIT,
) -> Path:
    ensure_assets_dir()
    output_path = ASSETS_DIR / f"{slug}.{fmt}"
    if fmt == "svg":
        image_bytes = _normalize_svg_for_display(
            image_bytes, target_width=svg_target_width, fit=svg_fit
        )
    output_path.write_bytes(image_bytes)
    # Clean up any legacy PNG for the same slug to avoid confusion (best effort).
    legacy_png = ASSETS_DIR / f"{slug}.png"
    try:
        if legacy_png.exists():
            legacy_png.unlink()
    except OSError:
        pass
    return output_path


def _normalize_svg_for_display(
    svg_bytes: bytes, target_width: int = SVG_TARGET_WIDTH, fit: str = SVG_FIT
) -> bytes:
    """Give the SVG an explicit large width/height so it scales up well fullscreen.

    - Adds or replaces width/height attributes on the <svg> root using the viewBox ratio
    - Adds preserveAspectRatio if missing
    - Leaves viewBox untouched
    """
    try:
        svg = svg_bytes.decode("utf-8")
    except UnicodeDecodeError:
        return svg_bytes

    # Find the viewBox.
    m = re.search(r"viewBox=\"([\d\.]+)\s+([\d\.]+)\s+([\d\.]+)\s+([\d\.]+)\"", svg)
    if not m:
        # If there is no viewBox, still set the width only.
        svg = re.sub(
            r"<svg(\s|>)",
            lambda mm: f"<svg width=\"{target_width}px\" " + ("" if mm.group(1) == ">" else ""),
            svg,
            count=1,
        )
        return svg.encode("utf-8")

    _, _, vb_w, vb_h = m.groups()
    try:
        vb_w_f = float(vb_w)
        vb_h_f = float(vb_h)
        target_height = int(round(target_width * vb_h_f / vb_w_f)) if vb_w_f > 0 else target_width
    except (TypeError, ValueError):
        target_height = target_width

    def repl_svg_tag(match: re.Match) -> str:
        tag = match.group(0)
        # Remove any inline style to avoid max-width constraints injected by the renderer.
        tag = re.sub(r"\sstyle=\"[^\"]*\"", "", tag)
        if re.search(r"\bwidth=\"", tag):
            tag = re.sub(r"\bwidth=\"[^\"]*\"", f"width=\"{target_width}px\"", tag)
        else:
            tag = tag.replace("<svg", f"<svg width=\"{target_width}px\"")

        if re.search(r"\bheight=\"", tag):
            tag = re.sub(r"\bheight=\"[^\"]*\"", f"height=\"{target_height}px\"", tag)
        else:
            tag = tag.replace("<svg", f"<svg height=\"{target_height}px\"", 1)

        target_fit = fit if fit in {"meet", "slice", "none"} else "meet"
        if "preserveAspectRatio" not in tag:
            tag = tag.replace("<svg", f"<svg preserveAspectRatio=\"xMidYMid {target_fit}\"", 1)
        else:
            tag = re.sub(
                r"preserveAspectRatio=\"[^\"]*\"",
                f"preserveAspectRatio=\"xMidYMid {target_fit}\"",
                tag,
            )
        return tag

    svg = re.sub(r"<svg[^>]*>", repl_svg_tag, svg, count=1)
    return svg.encode("utf-8")


def main(argv: Iterable[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Render Mermaid diagrams from README.md")
    parser.add_argument(
        "--format", choices=["png", "svg"], default="svg", help="Output image format"
    )
    parser.add_argument(
        "--engine",
        choices=["auto", "mmdc", "kroki"],
        default="auto",
        help="Rendering engine preference order",
    )
    parser.add_argument("--force", action="store_true", help="Re-render even if output files exist")
    parser.add_argument("--kroki-url", default="https://kroki.io", help="Kroki base URL")
    parser.add_argument(
        "--width", type=int, default=1600, help="Width hint for mermaid-cli fallback"
    )
    parser.add_argument(
        "--height", type=int, default=None, help="Height hint for mermaid-cli fallback"
    )
    parser.add_argument(
        "--svg-width",
        type=int,
        default=SVG_TARGET_WIDTH,
        help="Target width for output SVG to improve fullscreen sizing",
    )
    parser.add_argument(
        "--svg-fit",
        choices=["meet", "slice", "none"],
        default=SVG_FIT,
        help="preserveAspectRatio scaling behaviour for SVGs",
    )
    args = parser.parse_args(list(argv) if argv is not None else None)

    if not README_PATH.exists():
        print(f"README not found at {README_PATH}", file=sys.stderr)
        return 2

    blocks = extract_mermaid_blocks(README_PATH)
    if not blocks:
        print("No mermaid blocks found in README.")
        return 0

    rendered = 0
    for block in blocks:
        out_path = ASSETS_DIR / f"{block.slug}.{args.format}"
        if out_path.exists() and not args.force:
            print(f"Skip existing: {out_path}")
            continue

        # Engine selection: mmdc (local) -> npx mmdc -> Kroki.
        errors: list[str] = []

        def try_mmdc_chain() -> bytes | None:
            try:
                return render_with_mmdc(
                    block.code, fmt=args.format, width=args.width, height=args.height
                )
            except Exception as mmdc_error:
                errors.append(f"mmdc error: {mmdc_error}")
                try:
                    return render_with_npx_mmdc(
                        block.code, fmt=args.format, width=args.width, height=args.height
                    )
                except Exception as npx_error:
                    errors.append(f"npx mmdc error: {npx_error}")
                    return None

        def try_kroki_only() -> bytes | None:
            try:
                return render_with_kroki(block.code, fmt=args.format, kroki_url=args.kroki_url)
            except Exception as kroki_error:
                errors.append(f"kroki error: {kroki_error}")
                return None

        if args.engine == "mmdc":
            img_bytes = try_mmdc_chain()
        elif args.engine == "kroki":
            img_bytes = try_kroki_only()
        else:  # auto
            img_bytes = try_mmdc_chain()
            if img_bytes is None:
                img_bytes = try_kroki_only()

        if img_bytes is None:
            print(
                f"Failed to render '{block.title}'. Errors: {' | '.join(errors)}",
                file=sys.stderr,
            )
            continue

        dest = write_output(
            block.slug,
            img_bytes,
            args.format,
            svg_target_width=args.svg_width,
            svg_fit=args.svg_fit,
        )
        print(f"Rendered: {block.title} -> {dest}")
        rendered += 1

    print(f"Done. Rendered {rendered} diagram(s). Outputs in: {ASSETS_DIR}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
