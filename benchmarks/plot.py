"""Generate the README figure from the actual score file with the standard library."""

import json
from pathlib import Path


def main():
    data = json.loads(Path("evidence/results.json").read_text())["summary"]
    labels = ["Constraints", "MLP", "GINE", "Geometry", "Graph statistics", "Properties"]
    svg = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="920" height="346" viewBox="0 0 920 346">',
        '<rect width="100%" height="100%" fill="#f1f5f8"/>',
        '<g font-family="sans-serif" font-size="16" fill="#163249">',
        '<text x="26" y="34" font-weight="bold">Hit@1 across 120 held-out queries</text>',
        '<text x="26" y="60" font-size="14">Whiskers show one sample standard deviation over three training seeds. Other methods are fixed.</text>',
    ]
    for i, name in enumerate(labels):
        item = data[name]["test"]["Hit@1"]
        x = 206 + 574 * item["mean"]
        e = 574 * (item["sd"] or 0)
        y = 86 + 42 * i
        color = "#037a77" if e else "#48657e"
        svg.extend(
            [
                f'<text x="26" y="{y + 17}">{name}</text>',
                f'<rect x="206" y="{y}" width="574" height="22" fill="#dfe7ed"/>',
                f'<rect x="206" y="{y}" width="{x - 206}" height="22" fill="{color}"/>',
                f'<text x="807" y="{y + 17}">{item["mean"]:.1%}</text>',
            ]
        )
        if e:
            svg.append(
                f'<path d="M{x - e} {y + 4}v14m0 -7h{2 * e}m0 -7v14" fill="none" stroke="#132c40" stroke-width="2"/>'
            )
    Path("evidence/benchmark.svg").write_text("\n".join(svg + ["</g></svg>"]))


if __name__ == "__main__":
    main()
