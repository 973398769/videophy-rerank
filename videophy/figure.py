"""Draw the comparison directly from the summary, with no plotting dependency."""

from math import ceil


def chart(primary):
    rows = [
        ("random", "Random choice", "#8b9bae"),
        ("product", "Product of scores", "#657e99"),
        ("identity", "Generator only", "#24519a"),
        ("joint", "Generator + scores", "#077869"),
    ]
    metrics = primary["metrics"]
    delta = primary["contrasts"]["joint - identity"]
    limit = max(0.5, ceil(max(metrics[k]["hi"] for k, _, _ in rows) * 10) / 10)

    def x(r):
        return 248 + 536 * r / limit

    buf = [
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 920 390" width="920" height="390" role="img">',
        "<title>Top-1 joint pass rate by selection method</title>",
        '<rect width="920" height="390" rx="12" fill="#f6f8fb"/>',
        '<g font-family="Arial, Helvetica, sans-serif" fill="#1b2e45">',
        '<text x="30" y="42" font-size="24" font-weight="bold">Top-1 joint pass rate</text>',
        f'<text x="890" y="41" font-size="17" text-anchor="end">{primary["prompts"]:,} prompts  /  {primary["candidates"]:,} candidates</text>',
    ]
    for j in range(6):
        tick = limit * j / 5
        pos = x(tick)
        buf.append(f'<path d="M{pos:.2f} 88 v190" stroke="#d4deea"/>')
        buf.append(
            f'<text x="{pos:.2f}" y="78" fill="#52657c" font-size="15" text-anchor="middle">{tick:.0%}</text>'
        )
    for i, (key, label, color) in enumerate(rows):
        y = 110 + i * 48
        a = metrics[key]
        left, right = x(a["lo"]), x(a["hi"])
        buf.extend(
            [
                f'<text x="30" y="{y + 6}" font-size="18">{label}</text>',
                f'<rect x="248" y="{y - 10}" width="{x(a["mean"]) - 248:.2f}" height="20" rx="2" fill="{color}"/>',
                f'<path d="M{left:.2f} {y} H{right:.2f} M{left:.2f} {y - 5} v10 M{right:.2f} {y - 5} v10" stroke="#12253b" stroke-width="2"/>',
                f'<circle cx="{x(a["mean"]):.2f}" cy="{y}" r="5" fill="#fff" stroke="#12253b" stroke-width="2"/>',
                f'<text x="890" y="{y + 6}" font-size="18" font-weight="bold" text-anchor="end">{a["mean"]:.2%}</text>',
            ]
        )
    buf.extend(
        [
            '<path d="M30 295 H890" stroke="#cad6e4"/>',
            '<text x="30" y="329" font-size="19" font-weight="bold" fill="#075f55">'
            f"Adding scores to generator identity: {delta['mean'] * 100:+.2f} pp "
            f"(paired 95% CI {delta['lo'] * 100:+.2f} to {delta['hi'] * 100:+.2f})</text>",
            '<text x="30" y="361" font-size="16" fill="#52657c">Whiskers show 95% bootstrap intervals across prompts. Both rankers use the same five folds.</text>',
            "</g></svg>",
        ]
    )
    return "\n".join(buf) + "\n"
