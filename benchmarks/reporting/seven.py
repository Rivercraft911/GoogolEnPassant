"""Refresh a local seven-player progress page from training logs only."""
import argparse
from datetime import datetime
from html import escape
from pathlib import Path
import time

from .learning_curve import snapshot

LABEL = {"compact": "Compact", "reply": "Reply", "compact-reply": "CompactReply", "echo": "Echo",
         "pawn": "Pawn · legal", "workspace": "Workspace", "pawn-full": "Pawn · full"}


def render(data, refresh):
    rows = data["players"]
    latest = datetime.fromisoformat(data["as_of"])
    stale = (datetime.now(latest.tzinfo) - latest).total_seconds() > 300
    ended = all(rows[k]["status"] == "complete" for k in LABEL)
    stopped = any(rows[k]["status"] == "stopped" for k in LABEL)
    remaining = data["examples_left"]
    hours = [x["hours_left"] for x in data["pace"]]
    eta = f"{min(hours):.2f}–{max(hours):.2f} h" if hours else "Collecting data"
    if ended or stopped or stale or not remaining:
        eta = "Complete" if ended else "Check logs" if stopped or stale else "Evaluating"
    meta = '<meta http-equiv="refresh" content="45">' if refresh and not ended else ""
    body = []
    for key in ("compact-reply", "echo", "compact", "reply", "workspace", "pawn", "pawn-full"):
        row = rows[key]
        scores = row["scores"]
        scores_html = "".join(f'<td>{scores[n]:.2%}</td>' if n in scores else "<td>—</td>"
                              for n in (500000, 1000000, 2000000, 5000000))
        phase = "Stopped" if row["status"] == "stopped" else row["next_phase"].capitalize()
        body.append(f"""<tr><th scope="row">{LABEL[key]}</th>
            <td><progress value="{row["seen"]}" max="10000000"></progress>{row["seen"]:,}</td>
            <td>{row["step"]:,}<small>{escape(phase)}</small></td>{scores_html}</tr>""")
    return f"""<!doctype html><html lang="en"><head><meta charset="utf-8">{meta}
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Seven players · GoogolEnPassant</title><style>
*{{box-sizing:border-box}}body{{font:16px/1.5 -apple-system,BlinkMacSystemFont,sans-serif;font-variant-numeric:tabular-nums;
margin:auto;width:min(1080px,94%);padding:38px 0;background:#f8f7f0;color:#142342}}
h1{{font-size:clamp(34px,5vw,54px);line-height:1.1;letter-spacing:-.05em;margin:15px 0}}
section{{display:flex;gap:28px;flex-wrap:wrap;background:#142342;color:#ffdc69;border-radius:14px;padding:22px;margin:24px 0;justify-content:space-between}}
section b{{font-size:clamp(23px,3vw,32px);letter-spacing:-.04em}}small{{display:block;font-size:13px;color:#55617b;font-weight:500}}
section small{{color:#e1e6fc}}.box{{overflow-x:auto;border:1px solid #d6d7df;border-radius:14px}}
table{{border-collapse:collapse;background:#fffefa;width:100%;text-align:right;font-size:15px}}
td,th{{padding:10px 13px;white-space:nowrap;border-bottom:1px solid #e6e7ee}}th:first-child{{text-align:left}}
tbody tr:nth-child(-n+2){{background:#fff1be}}progress{{width:92px;display:block;margin-left:auto;accent-color:#3049bb}}
p{{color:#475572;max-width:86ch}}a{{color:#3049bb}}@media(max-width:540px){{body{{padding:18px 0}}td,th{{padding:9px}}section{{gap:13px}}}}
</style></head><body><b>GoogolEnPassant / Training</b>
<h1>Seven players. Ten million boards each.</h1>
<p>Latest logged event on {latest:%b %d at %H:%M:%S %z}. Check this time if the Mac sleeps or the SSD disconnects.</p>
<section><b>{1-remaining/70000000:.1%}<small>Training complete</small></b>
<b>{remaining:,}<small>Position visits remaining</small></b><b>{eta}<small>Estimated active training left</small></b></section>
<div class="box"><table><thead><tr><th>Player</th><th>Boards seen</th><th>Updates</th>
<th>500k</th><th>1M</th><th>2M</th><th>5M</th></tr></thead><tbody>{''.join(body)}</tbody></table></div>
<p>Compare within a column. Each percentage measures agreement with a top engine move on the same 32,768 development boards.
The final 10M test uses separate boards. A dash means that checkpoint has no reported score yet.</p>
<p>Each player takes 9,780 updates. The estimate uses overall progress in overlapping 5–25 minute windows.
Allow more time for evaluations and interruptions. The wider pilot stopped at 500k and has no remaining work.</p>
<a href="Half-Pawn.html">Explore the 500k results and replay the matches →</a></body></html>""", ended or stopped


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("v5", type=Path)
    parser.add_argument("v6", type=Path)
    parser.add_argument("outputs", nargs="+", type=Path)
    parser.add_argument("--watch", action="store_true")
    args = parser.parse_args()
    while True:
        data = snapshot([args.v5, args.v6 / "compact-reply", args.v6 / "echo"],
                        [args.v6 / "compact-reply-control"])
        page, done = render(data, args.watch)
        for output in args.outputs:
            tmp = output.with_suffix(".html.tmp")
            tmp.write_text(page)
            tmp.replace(output)
        if done or not args.watch:
            break
        time.sleep(30)
