#!/usr/bin/env python3
"""Replace pdoc-generated content between markers in the API reference.

This script reads pdoc-generated markdown files and replaces the content
between HTML comment markers in the curated API reference document.
Content outside the markers is preserved exactly.

Markers follow this pattern:
    <!-- pdoc:start Module.Class -->
    ... auto-generated content ...
    <!-- pdoc:end Module.Class -->

Usage:
    python scripts/update_api_docs.py \
        --pdoc-dir /tmp/pdoc-output \
        --docs-file docs/api-reference.md
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path


def find_markers(content: str) -> list[tuple[str, int, int, int, int]]:
    """Find all pdoc marker pairs in the content.

    Returns a list of tuples: (identifier, start_marker_pos, start_content_pos,
    end_marker_pos, end_content_pos).
    """
    pattern = re.compile(
        r'<!--\s*pdoc:start\s+([\w.]+)\s*-->.*?'
        r'<!--\s*pdoc:end\s+\1\s*-->',
        re.DOTALL,
    )
    markers = []
    for match in pattern.finditer(content):
        identifier = match.group(1)
        full_match = match.group(0)
        start_marker_end = full_match.find('-->') + 3
        end_marker_start = full_match.rfind('<!--')
        markers.append((
            identifier,
            match.start(),
            match.start() + start_marker_end,
            match.start() + end_marker_start,
            match.end(),
        ))
    return markers


def load_pdoc_content(pdoc_dir: Path, identifier: str) -> str | None:
    """Load pdoc-generated markdown for a given identifier.

    Tries common file naming patterns:
    - Module.Class.md
    - module/class.md
    - module.md (for module-level docs)
    """
    # Try direct file match
    direct = pdoc_dir / f"{identifier}.md"
    if direct.exists():
        return direct.read_text()

    # Try nested path (Module/Class.md)
    parts = identifier.split('.')
    if len(parts) >= 2:
        nested = pdoc_dir / parts[0] / f"{parts[1]}.md"
        if nested.exists():
            return nested.read_text()

    # Try module-level (just the first part)
    module = pdoc_dir / f"{parts[0]}.md"
    if module.exists():
        return module.read_text()

    return None


def replace_markers(content: str, pdoc_dir: Path) -> tuple[str, list[str]]:
    """Replace content between markers with pdoc output.

    Returns (new_content, list_of_replaced_identifiers).
    """
    markers = find_markers(content)
    replaced = []

    # Work backwards to preserve positions
    for identifier, start_pos, content_start, content_end, end_pos in reversed(markers):
        pdoc_content = load_pdoc_content(pdoc_dir, identifier)
        if pdoc_content is not None:
            # Replace content between markers (keep the markers themselves)
            new_content = (
                content[:content_start]
                + "\n" + pdoc_content + "\n"
                + content[content_end:]
            )
            content = new_content
            replaced.append(identifier)
        else:
            print(f"Warning: No pdoc output found for '{identifier}'", file=sys.stderr)

    return content, replaced


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Replace pdoc-generated content between markers in API reference."
    )
    parser.add_argument(
        '--pdoc-dir',
        type=Path,
        required=True,
        help='Directory containing pdoc-generated markdown files',
    )
    parser.add_argument(
        '--docs-file',
        type=Path,
        required=True,
        help='Path to the API reference markdown file',
    )
    args = parser.parse_args()

    if not args.pdoc_dir.exists():
        print(f"Error: pdoc directory not found: {args.pdoc_dir}", file=sys.stderr)
        return 1

    if not args.docs_file.exists():
        print(f"Error: docs file not found: {args.docs_file}", file=sys.stderr)
        return 1

    content = args.docs_file.read_text()
    new_content, replaced = replace_markers(content, args.pdoc_dir)

    if replaced:
        args.docs_file.write_text(new_content)
        print(f"Updated {len(replaced)} section(s): {', '.join(replaced)}")
    else:
        print("No markers found or no matching pdoc output.")

    return 0


if __name__ == '__main__':
    sys.exit(main())
