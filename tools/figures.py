"""Rebuild the repository illustrations from the playground artwork and logs."""
import csv
import json
from pathlib import Path
import re

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "experiment"
TEAL, RUST = "#135968", "#953c22"


def svg(w, h, title, body):
    return (f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}" '
            f'font-family="Arial, Helvetica, sans-serif"><title>{title}</title>\n{body}\n</svg>\n')


def write(filename, w, h, title, body):
    (OUT/filename).write_text(svg(w, h, title, body), encoding="utf-8")


def output_chart():
    """Accumulate each call's output only when the count was recorded."""
    with (OUT/"calls.csv").open(newline="", encoding="utf-8") as file:
        rows = list(csv.DictReader(file))
    summary = json.loads((OUT/"usage.json").read_text(encoding="utf-8"))
    title = "Cumulative assistant output tokens"
    parts = ['<rect width="900" height="385" rx="15" fill="#faf8f3"/>',
             f'<text x="32" y="39" font-size="21" font-weight="bold" fill="#203936">{title}</text>',
             '<text x="865" y="39" text-anchor="end" font-size="17" fill="#49524f">Time since prompt</text>']
    for k in range(0, 81, 20):
        y = 332 - k*3.2
        parts.append(f'<path d="M70 {y:g}H850" stroke="#d4d8d0"/>'
                     f'<text x="57" y="{y+5:g}" text-anchor="end" font-size="16" fill="#49524f">{str(k)+"k" if k else "0"}</text>')
    for minute in range(0, 41, 5):
        x = 70 + minute*19.5
        parts.append(f'<text x="{x:g}" y="361" text-anchor="middle" font-size="16" fill="#49524f">{minute}m</text>')
    for key, ink in (("astra", TEAL), ("opus", RUST)):
        total, path = 0, ["M70 332"]
        for r in rows:
            if r["builder"] != key:
                continue
            total += int(r["output_tokens"])
            x = 70 + int(r["recorded_ms"])*19.5/60000
            y = 332 - total*0.0032
            path.append(f"H{x:.2f}V{y:.2f}")
        model = summary[key]["assistant"]
        seconds = round(summary[key]["run_completed_ms"]/1000)
        when = f"{seconds//60}m {seconds%60:02d}s"
        label_x, label_y = (846, 168) if key == "astra" else (266, 168)
        line_end = 145 if key == "astra" else 202
        parts.extend([f'<path d="{" ".join(path)}" fill="none" stroke="{ink}" stroke-width="3.3" stroke-linejoin="round"/>',
                      f'<path d="M{x:.2f} {y:.2f}V{line_end}" stroke="{ink}" stroke-width="1.5" stroke-dasharray="4 5"/>',
                      f'<circle cx="{x:.2f}" cy="{y:.2f}" r="6" fill="{ink}" stroke="#faf8f3" stroke-width="2"/>',
                      f'<g text-anchor="end" fill="{ink}" font-size="18">'
                      f'<text x="{label_x}" y="{label_y}" font-weight="bold">{model}</text>'
                      f'<text x="{label_x}" y="{label_y+24}">{total:,} in {when}</text></g>'])
    return svg(900, 385, title, "\n".join(parts))


def cover():
    html = (ROOT / "duel/public/index.html").read_text(encoding="utf-8")
    bits = []
    for i,(name,writer,effort,bg,ink) in enumerate((
        ("River","GPT 6.3 Astra","Persistent effort","#dcece9",TEAL),
        ("Poet","Claude Opus 5.6","High effort","#fae8d8",RUST))):
        scene = re.search(fr'id="{name.lower()}Scene">\s*<svg[^>]*>(.*?)</svg>',html,re.S)[1]
        bits.append(f'''<g transform="translate({i*610} 0)">
<defs><clipPath id="cut{i}"><rect width="590" height="246" rx="22"/></clipPath>
<linearGradient id="wash{i}"><stop offset="0.35" stop-color="{bg}"/>
<stop offset="0.72" stop-color="{bg}" stop-opacity="0"/></linearGradient></defs>
<g clip-path="url(#cut{i})"><rect width="590" height="246" fill="{bg}"/>
<g transform="translate(20.4 54) scale(1.6)" fill="none">{scene}</g>
<rect width="590" height="246" fill="url(#wash{i})"/></g>
<g fill="{ink}"><text x="34" y="52" font-size="26" font-weight="bold">{writer}</text>
<text x="35" y="84" font-size="21">{effort}</text>
<text x="30" y="193" font-family="Georgia,DejaVu Serif,serif" font-size="86" letter-spacing="-4">{name}</text></g></g>''')
    write("builders.svg",1200,246,"GPT 6.3 Astra built River with persistent effort. Claude Opus 5.6 built Poet with high effort.","".join(bits))


def chart(name,series,ticks,xticks,unit,ink,metric):
    pos = min(range(len(series)),key=lambda i:series[i][1])
    selected, minimum = series[pos]
    x = lambda n: 74+((n-series[0][0])/(series[-1][0]-series[0][0]))*771
    y = lambda n: 251-(n-ticks[0])/(ticks[-1]-ticks[0])*172
    label = f"{name} · {metric}"
    pieces = ['<rect width="900" height="310" rx="15" fill="#faf8f3"/>',
              f'<text x="32" y="38" font-weight="bold" font-size="20" fill="{ink}">{label}</text>',
              f'<text x="862" y="38" text-anchor="end" font-size="17" fill="#535c58">Lower is better</text>']
    for tick in ticks:
        yy=y(tick)
        pieces.append(f'<path d="M74 {yy:.2f}H845" stroke="#d4d8d0"/><text x="57" y="{yy+5:.2f}" text-anchor="end" font-size="16" fill="#49524f">{tick:.1f}</text>')
    for n in xticks:
        pieces.append(f'<text x="{x(n):.2f}" y="281" font-size="15" text-anchor="middle" fill="#49524f">{n:,}</text>')
    points = " ".join(f"{x(step):.2f},{y(value):.2f}" for step,value in series)
    pieces.append(f'<polyline points="{points}" stroke="{ink}" stroke-width="3.5" stroke-linejoin="round" fill="none"/>')
    for s,v in series:
        pieces.append(f'<circle cx="{x(s):.2f}" cy="{y(v):.2f}" r="3" fill="{ink}"/>')
    a,b=x(selected),y(minimum)
    pieces.append(f'''<line x1="{a:.2f}" y1="134" x2="{a:.2f}" y2="{b:.2f}" stroke="{ink}" stroke-width="1.5" stroke-dasharray="4 5"/>
<circle cx="{a:.2f}" cy="{b:.2f}" r="7" stroke="#faf8f3" stroke-width="2" fill="{ink}"/>
<text x="{a:.2f}" y="100" font-size="19" font-weight="bold" text-anchor="middle" fill="{ink}">Selected {unit} {selected:,}</text>
<text x="{a:.2f}" y="124" font-size="17" text-anchor="middle" fill="{ink}">{minimum:.4f}</text>''')
    write(name.lower()+"-validation.svg",900,310,label,"\n".join(pieces))


if __name__ == "__main__":
    cover()
    (OUT/"output.svg").write_text(output_chart(), encoding="utf-8")
    river = json.loads((ROOT/"astra/metrics.json").read_text())["history"]
    poet = json.loads((ROOT/"opus/poet_history.json").read_text())
    chart("River", [(r["epoch"],r["score"]) for r in river], [2,2.5,3,3.5,4],
          [1,4,7,10,13,16,19,22],"epoch",TEAL,"Mean of two validation losses by epoch")
    chart("Poet", [(s,v) for s,_,v in poet], [1.4,1.6,1.8,2,2.2],
          [100,400,700,1000,1300,1600,2000],"step",RUST,"Validation loss per character by step")
