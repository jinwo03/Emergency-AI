"""순위 비용(분) 가로 막대그래프를 SVG 로 그린다. compare_locations.py, compare_times.py 가 같이 쓴다.

panel = {"title": str, "subtitle": str | None,
         "hospitals": [{"rank", "name", "cost": {eta, treat, full, margin, crowd} | None,
                        "tag": str, "note": str, "note_color": str}]}
모든 패널이 같은 눈금을 써서 서로 비교할 수 있다.
"""
from html import escape

PARTS = [   # (키, 이름, 색)
    ("eta", "이동 시간", "#4F6D8A"),
    ("treat", "진료 불가 벌점", "#C2413B"),
    ("full", "만실 벌점", "#E39B2D"),
    ("margin", "병상 여유 벌점", "#C9B458"),
    ("crowd", "추천 쏠림", "#8A79B8"),
]
FONT = "Malgun Gothic, Apple SD Gothic Neo, Noto Sans KR, sans-serif"
RED = "#C2413B"
GREY = "#666"


def short(name: str, n: int = 16) -> str:
    for prefix in ("의료법인", "학교법인", "재단법인", "사회복지법인"):
        name = name.replace(prefix, "")
    name = name.strip()
    return name if len(name) <= n else name[: n - 1] + "…"


def render(title: str, subtitle: str, panels: list[dict]) -> str:
    width, left, right = 960, 250, 60
    bar_h, gap = 26, 12
    plot_w = width - left - right - 170          # 오른쪽에 합계·메모 자리
    totals = [sum(h["cost"].values()) for p in panels for h in p["hospitals"] if h.get("cost")]
    vmax = max(totals, default=10)
    vmax = max(10, -(-vmax // 10) * 10)          # 10분 단위로 올림
    scale = plot_w / vmax
    step = 10 if vmax <= 80 else 20

    out, y = [], 70
    out.append(f'<text x="24" y="36" font-size="22" font-weight="700">{escape(title)}</text>')
    out.append(f'<text x="24" y="58" font-size="13" fill="#555">{escape(subtitle)}</text>')
    for p in panels:
        hs = p["hospitals"]
        y += 26
        out.append(f'<text x="24" y="{y}" font-size="17" font-weight="700">{escape(p["title"])}</text>')
        if p.get("subtitle"):
            y += 20
            out.append(f'<text x="24" y="{y}" font-size="12" fill="{GREY}">{escape(p["subtitle"])}</text>')
        y += 12
        bottom = y + len(hs) * (bar_h + gap)
        for t in range(0, int(vmax) + 1, step):   # 눈금
            x = left + t * scale
            out.append(f'<line x1="{x:.1f}" y1="{y}" x2="{x:.1f}" y2="{bottom}" stroke="#E5E5E5"/>')
            out.append(f'<text x="{x:.1f}" y="{bottom + 14}" font-size="11" fill="#888" text-anchor="middle">{t}</text>')
        for h in hs:
            cy, ty = y + 4, y + 4 + bar_h * 0.68
            tag = f' ({h["tag"]})' if h.get("tag") else ""
            out.append(f'<text x="{left - 10}" y="{ty:.1f}" font-size="13" text-anchor="end">'
                       f'{h["rank"]}. {escape(short(h["name"]))}{escape(tag)}</text>')
            x = left
            for key, _, color in PARTS:
                v = (h.get("cost") or {}).get(key, 0.0)
                if v <= 0:
                    continue
                w = v * scale
                out.append(f'<rect x="{x:.1f}" y="{cy}" width="{w:.1f}" height="{bar_h}" fill="{color}"/>')
                if w >= 26:
                    out.append(f'<text x="{x + w / 2:.1f}" y="{ty:.1f}" font-size="11" fill="#fff" '
                               f'text-anchor="middle">{v:.0f}</text>')
                x += w
            if h.get("cost"):
                total = sum(h["cost"].values())
                out.append(f'<text x="{x + 6:.1f}" y="{ty:.1f}" font-size="12" font-weight="700">{total:.0f}분</text>')
                x += 50
            if h.get("note"):
                out.append(f'<text x="{x + 6:.1f}" y="{ty:.1f}" font-size="11" fill="{h.get("note_color", RED)}">'
                           f'{escape(short(h["note"], 30))}</text>')
            y += bar_h + gap
        y += 26
    lx = 24
    for _, label, color in PARTS:   # 범례
        out.append(f'<rect x="{lx}" y="{y}" width="14" height="14" fill="{color}"/>')
        out.append(f'<text x="{lx + 20}" y="{y + 12}" font-size="12">{label}</text>')
        lx += 30 + len(label) * 13
    height = y + 34
    return (f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}" '
            f'font-family="{FONT}" fill="#1A1A1A">\n<rect width="100%" height="100%" fill="#fff"/>\n'
            + "\n".join(out) + "\n</svg>\n")
