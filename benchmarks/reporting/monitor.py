"""Local HTML report for the five-player v5 run. Does not run models or access test inputs."""
import argparse
from datetime import datetime
from html import escape
import json
import os
from pathlib import Path
import time

LABEL = {"pawn": "Pawn · legal", "pawn-full": "Pawn · all moves",
         "workspace": "Workspace", "compact": "Compact", "reply": "Reply"}
DESCRIPTION = {
    "pawn": "Pawn with the same legal-move loss as our models.",
    "pawn-full": "Pawn trained on all 4,096 square pairs.",
    "workspace": "Eight blank slots read the board twice.",
    "compact": "Four blocks reused twice, plus eight slots.",
    "reply": "Each move gets a soft prediction of a reply.",
}


def read(path):
    return json.loads(path.read_text())


def write(path, text):
    temp = path.with_suffix(".html.tmp")
    temp.write_text(text, encoding="utf-8")
    temp.replace(path)


def snapshot(root, live):
    cfg = read(root / "config.json")
    events = []
    for line in (root / "events.jsonl").read_text().splitlines():
        try:
            events.append(json.loads(line))
        except json.JSONDecodeError:
            continue  # A writer might still be appending the last record.
    last = events[-1]
    names, target = cfg["arms"], cfg["target"]
    params = next(e["params"] for e in events if e["event"] == "ready")
    progress = {k: 0 for k in names}
    rates, saved = {}, {k: 0 for k in names}
    for e in events:
        if e["event"] in {"checkpoint", "update", "training"}:
            name = e["arm"]
            progress[name] = e["seen"]
            if "positions_s" in e:
                rates[name] = e["positions_s"]
            if e["event"] == "checkpoint":
                saved[name] = e["seen"]
    trained = sum(progress.values())
    pct = 100 * trained / (len(names) * target)
    current = last.get("arm")
    state = {"evaluating": "Evaluating", "stopped": "Stopped", "complete": "Complete"}.get(
        last["event"], "Training" if current else "Preparing")
    if not live and state not in ("Complete", "Stopped"):
        state = "Snapshot"
    dev = sorted(root.glob("dev-*.json"), key=lambda p: int(p.stem.split("-")[-1]))
    final = root / f"blind-{target}.json"
    metrics = read(final) if final.is_file() else read(dev[-1]) if dev else {}
    caption = ("Final check" if final.is_file() else
               f"After {int(dev[-1].stem.split('-')[-1]):,} boards each" if dev else "Awaiting first comparison")
    early_file = root.parent / "puzzles-500000.json"
    early = read(early_file)["arms"] if early_file.is_file() and not final.is_file() else {}
    puzzle_note = ("Puzzle counts are from the 500,000-board checkpoint while training continues."
                   if early else "Full and hard solves use the 10M checkpoints." if final.is_file()
                   else "Puzzle counts arrive at the end.")
    active = LABEL.get(current, "")
    total_files = len(list((root.parent / "data").glob("part??.json")))
    checked = len(list((root.parent / "data").glob("audit-part??.json")))
    rows, results = [], []
    for name in names:
        entry = metrics.get("arms", {}).get(name, {})
        puzzle = entry.get("puzzles", early.get(name, {}))
        percentage = 100 * progress[name] / target
        tag = "running" if live and current == name and state == "Training" else ""
        speed = f"{rates[name]:,}/s" if name in rates else "—"
        rows.append(f"""<div class="runner {tag}"><div><strong>{LABEL[name]}</strong>
            <span>{DESCRIPTION[name]}</span></div><div class="size">{params[name]:,}</div>
            <div class="meter"><div class="row"><b>{progress[name]:,}</b><span>{percentage:.1f}%</span></div>
            <progress value="{progress[name]}" max="{target}"></progress></div><div class="speed">{speed}</div></div>""")
        acc = f"{entry['accuracy']:.2%}" if "accuracy" in entry else "—"
        solved = f"{puzzle['solved']:,}" if puzzle else "—"
        hard = f"{puzzle['below_70']['solved']:,}" if "below_70" in puzzle else "—"
        results.append(f"<tr><td>{LABEL[name]}</td><td>{acc}</td><td>{solved}</td><td>{hard}</td></tr>")
    remaining = "Calculating"
    if all(k in rates for k in names):
        secs = sum((target-progress[k])/max(1, rates[k]) for k in names)
        remaining = f"{int(secs//3600)}h {int(secs%3600//60):02}m"
    if not live or not remaining or state == "Complete":
        remaining = "—"
    stamp = datetime.fromtimestamp(time.time()).strftime("%b %d · %H:%M:%S %Z")
    mode = "Refreshes every 20 seconds" if live else "Saved snapshot"
    page = TEMPLATE
    for key, value in dict(STATUS=state, ACTIVE=active, DATE=stamp, REMAINING=remaining,
                           DATA=str(total_files), VERIFIED=str(checked), PERCENT=f"{pct:.2f}",
                           TRAINED=f"{trained:,}", CHECKPOINT=f"{min(saved.values()):,}",
                           STAMP=str(int(time.time())), MODE=mode, LIVE="true" if live else "false",
                           CAPTION=caption, PUZZLE_NOTE=puzzle_note, LAST=last["time"]).items():
        page = page.replace(f"@{key}@", escape(value))
    return page.replace("@ROWS@", "".join(rows)).replace("@SCORES@", "".join(results))


TEMPLATE = """<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>10M training room · GoogolEnPassant</title>
<style>
*{box-sizing:border-box}body{--navy:#142342;--blue:#3049c4;--line:#cbd0db;--soft:#49597a;--gold:#ffda64;
background:#faf8f0;color:var(--navy);font:16px/1.45 -apple-system,BlinkMacSystemFont,Arial,sans-serif;
max-width:1030px;margin:auto;padding:18px 24px 48px;font-variant-numeric:tabular-nums}
header,.row,footer{display:flex;align-items:center;justify-content:space-between;gap:14px}header{border-bottom:2px solid;padding:0 0 15px}
header strong{font-size:21px;letter-spacing:-.6px}i,a{color:var(--blue);font-style:normal}
h1,h2{font:normal clamp(36px,6vw,58px)/1.05 Georgia,serif;letter-spacing:-.048em;margin:22px 0 12px}
h2{font-size:30px;letter-spacing:-.035em}p{margin:8px 0 16px}small,span,footer{font-size:14px;color:var(--soft)}
.hero{background:var(--navy);color:#faf8f0;padding:20px 24px;border-radius:16px;margin:20px 0 12px}
.hero span{color:#cedaff}.hero b{font:normal 40px/1 Georgia,serif;letter-spacing:-1.7px;color:var(--gold)}
.hero .row{gap:12px;flex-wrap:wrap}.hero .label{color:var(--gold);font-weight:650}.hero progress{margin:18px 0 12px;height:10px}
progress{appearance:none;display:block;width:100%;height:7px;border-radius:6px;overflow:hidden;border:0;margin-top:6px}
progress::-webkit-progress-bar{background:#d3dbef}progress::-webkit-progress-value{background:var(--blue)}
.hero progress::-webkit-progress-bar{background:#425476}.hero progress::-webkit-progress-value{background:var(--gold)}
.runner{display:grid;align-items:center;grid-template-columns:1.6fr .65fr 1fr .54fr;padding:13px 12px;gap:14px;border-bottom:1px solid var(--line)}
.runner strong{font-size:17px}.runner span{display:block;font-size:13px}.size,.speed{text-align:right}
.runner.running{background:#e3e9ff;border-radius:10px;border-color:transparent}.running strong:before{content:'● ';font-size:12px;color:var(--blue)}
.runner.hd{font-size:13px;color:var(--soft);font-weight:600;padding-bottom:6px}
.metric{display:grid;grid-template-columns:1.6fr 1fr;gap:22px;margin-top:28px;border-top:2px solid}
table{border-collapse:collapse;text-align:right;width:100%;font-size:15px}th,td{padding:8px 4px;border-bottom:1px solid var(--line)}
th{font-size:12px;color:var(--soft)}td:first-child,th:first-child{text-align:left}
.goal{padding:16px 20px;background:#fff0b3;border-radius:13px;margin:22px 0}.goal h2{margin:2px 0 12px}.goal p{font-size:15px}
footer{border-top:1px solid var(--line);padding-top:16px;margin-top:22px;flex-wrap:wrap}#stale{background:#ffedca;padding:10px}
@media(max-width:700px){body{padding:12px 14px 40px}header{align-items:start;flex-direction:column;gap:1px}.hero{padding:16px}.hero .row{gap:5px}
.runner{grid-template-columns:minmax(0,1fr) auto;padding:13px 6px;gap:8px}.hd{display:none}.runner span{font-size:12px}.runner .size:after{content:' params';font-size:11px}.metric{grid-template-columns:1fr;gap:0}.speed{font-size:14px}.hero b{font-size:34px}table{font-size:13px}th{font-size:11px}}
</style></head><body>
<header><strong><i>♞</i> GoogolEnPassant</strong><small>v5 &nbsp; / &nbsp; @DATE@</small></header>
<h1>Ten million boards per player.</h1>
<p>Five runs, one shuffled dataset. Every player starts from scratch and stays under a million parameters.</p>
<div id="stale" hidden>This snapshot is older than two minutes. Check the SSD run log for current progress.</div>
<div class="hero"><div class="row"><div><span class="label">@STATUS@ &nbsp; @ACTIVE@</span><br>@TRAINED@ of 50,000,000 total examples</div><b>@PERCENT@%</b></div>
<progress value="@PERCENT@" max="100"></progress>
<div class="row"><span>@DATA@ of 20 shards prepared · @VERIFIED@ audited</span>
<span>Estimated training left &nbsp; @REMAINING@</span></div></div>
<div class="runner hd"><div>Player</div><div class="size">Parameters</div><div>Positions seen</div><div class="speed">Latest speed</div></div>
@ROWS@
<p><small>Last shared checkpoint at @CHECKPOINT@ boards. Models take turns on the same GPU. Time estimates use the latest speeds and exclude evaluation and pauses.</small></p>
<div class="metric"><section><h2>@CAPTION@</h2>
<table><thead><tr><th>Player</th><th>Engine match</th><th>Full solves</th><th>Hard solves</th></tr></thead><tbody>@SCORES@</tbody></table>
<p><small>Engine match gives credit for ties. We check 32,768 development positions after 0.5M, 1M, 2M and 5M boards per model, then use a fresh set at 10M. @PUZZLE_NOTE@</small></p></section>
<section class="goal"><h2>Chasing 95%</h2><p><strong>9,500 of 10,000</strong> complete puzzle lines. Released Pawn solved 7,464 after training on 180M positions.</p>
<p><strong>3,590 of 3,778</strong> in the harder group. This combines rating bands where released Pawn scored below 70%. It solved 1,812 there.</p>
<p>In both groups a single wrong move fails the line. The target is a research goal.</p></section></div>
<footer><span>@MODE@ · Apple M4 Pro · MLX · Muon + AdamW</span><a href="https://github.com/Rivercraft911/GoogolEnPassant">Private project ↗</a></footer>
<script>
if(@LIVE@){if(Date.now()/1000-@STAMP@>120)document.getElementById('stale').hidden=false;
setTimeout(()=>location.reload(),20000)}
</script></body></html>"""


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("runs", type=Path)
    p.add_argument("outputs", type=Path, nargs="+")
    p.add_argument("--watch-pid", type=int)
    args = p.parse_args()
    while True:
        live = bool(args.watch_pid)
        if live:
            try:
                os.kill(args.watch_pid, 0)
            except ProcessLookupError:
                live = False
        if read(args.runs / "latest.json")["event"] in ("stopped", "complete"):
            live = False
        page = snapshot(args.runs, live)
        for path in args.outputs:
            write(path, page)
        if not live:
            break
        time.sleep(12)


if __name__ == "__main__":
    main()
