"""The coaching view of the paper (Fig. 7): replay page of tools/lap_report.py -> coaching_view.html.

    python tools/lap_report.py DATA OUT --drivers real_a --no-brief --title "Coaching view, driver E, Monza" --name-driver "Driver's lap" \\
        --name-ref "RL lap in the driver's style" --short-driver Driver --short-ref "RL lap" --labels "real_a=Driver E"
    python tools/gui/make_gui_page.py OUT                    # reads OUT/replay.html, writes OUT/coaching_view.html

The page keeps its normal views untouched; the paper layout (#paper=1, the default of this file) is a separate renderer, pro_view.js (next to this file):
a detailed open-wheel car (the RL lap as a translucent ghost), road with kerbs and white lines, grass, tree line, racing-line ribbons, the braking points of both laps,
a formal instrument panel, the track map above with the section in view marked, and the advice card at the bottom. It fills the window; arrow keys step the time, space plays.
Hash options after the address: t (seconds since the start of the section), h and back (camera height and distance), zoom, ui (text scale, default window width / 560), s (section index), d, m, c;
#autoplay=1 starts playing, #noctl=1 hides the control bar (it shows only while the mouse is at the bottom edge of the window).
The advice cards come from OUT/coaching/coach_live_<driver>.json, written by tools/coach_live.py (language-model call, needs OPENAI_API_KEY)."""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent                                   # pro_view.js
OUT = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("replay")        # the folder of tools/lap_report.py
h = (OUT / "replay.html").read_text(encoding="utf-8")


def sub(old, new):
    global h
    assert h.count(old) == 1, (h.count(old), old[:80])
    h = h.replace(old, new)


sub('const HASH = Object.fromEntries(location.hash.slice(1).split("&").filter(Boolean).map(p => p.split("=")).map(([k, v]) => [k, decodeURIComponent(v || "")]));',
    'const HASH = Object.assign({fig: "1", paper: "1", d: "real_a", m: "moment", s: "7", c: "driver", t: "1.5", h: "3.4", back: "12", zoom: "1.1", phi: "-0.25"}, '
    'Object.fromEntries(location.hash.slice(1).split("&").filter(Boolean).map(p => p.split("=")).map(([k, v]) => [k, decodeURIComponent(v || "")])));')
sub('const COL = {driver:"#555555", keep:"#0072B2"};',
    'const PAPER = !!HASH.paper; let UI = PAPER ? parseFloat(HASH.ui || "2") : 1;\nif (PAPER){ document.body.classList.add("paper"); document.documentElement.style.setProperty("--u", UI); }\n'
    'const COL = {driver:"#555555", keep: PAPER ? "#D55E00" : "#0072B2"};')
sub('function sizeView(){ const W = FIG ?', 'function sizeView(){ const W = HASH.pw ? parseInt(HASH.pw) : PAPER ? window.innerWidth : FIG ?')
sub('H = FIG ? Math.round(Math.max(480, Math.min(W * 0.5, window.innerHeight - 430))) :', 'H = HASH.ph ? parseInt(HASH.ph) : PAPER ? window.innerHeight : FIG ? Math.round(Math.max(480, Math.min(W * 0.5, window.innerHeight - 430))) :')
sub('FPX = 600 * H / 560; }', 'FPX = 600 * H / 560 * (HASH.zoom ? parseFloat(HASH.zoom) : 1); if (PAPER && !HASH.ui){ UI = Math.min(W / 560, H / 322); document.documentElement.style.setProperty("--u", UI); } }')
sub('if (chase) drawChase(st); else draw2d(st);', 'if (chase){ if (PAPER) drawChasePro(st); else drawChase(st); } else draw2d(st);')
sub('c.style.top = (cv.offsetTop + cv.height - c.offsetHeight - 16) + "px"; }', 'c.style.top = (cv.offsetTop + cv.height - c.offsetHeight - (PAPER ? 14 * UI : 16)) + "px"; if (PAPER && typeof placeCtl === "function") placeCtl(c); }')
sub("traces(st); coachUpdate(st.driver.p);", "if (!PAPER) traces(st); coachUpdate(st.driver.p);")
sub("if (H.selftest){", "if (HASH.autoplay){ $(\"play\").click(); }\nif (H.selftest){")
sub("// ---- view size:", (HERE / "pro_view.js").read_text(encoding="utf-8") + "\n// ---- view size:")
sub("</style>", """body.paper header,body.paper #trace,body.paper #diff,body.paper #gapc,body.paper #scrub,body.paper #clock,body.paper #hint,body.paper #c_stoplab,body.paper .panel,body.paper #about{display:none!important}
body.paper{margin:0;background:#fff;overflow:hidden}body.paper main{padding:0;gap:0}body.paper .left{width:auto!important}body.paper canvas{border:0;margin:0;display:block;cursor:default}
body.paper #coach{left:calc(14px * var(--u));right:calc(14px * var(--u));min-height:0;padding:calc(9px * var(--u)) calc(14px * var(--u)) calc(11px * var(--u));border:0;border-top:calc(2px * var(--u)) solid #1b1f24;border-radius:0;background:rgba(255,255,255,.95);box-shadow:0 calc(2px * var(--u)) calc(10px * var(--u)) rgba(0,0,0,.24)}
body.paper #coach::after{content:"COACHING ADVICE";position:absolute;right:calc(14px * var(--u));top:calc(9px * var(--u));font:600 calc(8.5px * var(--u)) "Segoe UI",system-ui,Arial,sans-serif;letter-spacing:.14em;color:#6b7280}
body.paper #coach .top{gap:calc(10px * var(--u));margin-bottom:calc(4px * var(--u));align-items:baseline}
body.paper #coach .badge{font:600 calc(9px * var(--u)) "Segoe UI",system-ui,Arial,sans-serif;letter-spacing:.12em;text-transform:uppercase;color:#1b1f24;background:none;padding:0;border-radius:0}
body.paper #coach .head{font:italic 600 calc(13px * var(--u)) "Times New Roman",Georgia,serif;color:#111}
body.paper #coach .say{font:calc(13px * var(--u))/1.4 "Times New Roman",Georgia,serif;min-height:0;color:#111}
body.paper #coach .meta{display:none}
#ctl{display:none}
body.paper #ctl{display:flex;position:fixed;left:50%;bottom:8px;transform:translateX(-50%);gap:10px;align-items:center;padding:4px 14px;background:rgba(20,24,30,.9);border-radius:18px;opacity:0;pointer-events:none;transition:opacity .15s;z-index:5}
body.paper #ctl.show{opacity:1;pointer-events:auto}
body.paper #ctl button{background:none;border:0;color:#fff;font-size:16px;cursor:pointer;padding:0 4px;min-width:26px}
body.paper #ctl input[type=range]{width:340px;cursor:pointer}
body.paper #ctl select{font-size:12px;background:#2b323b;color:#fff;border:0;padding:1px 2px}
</style>""")
(OUT / "coaching_view.html").write_text(h, encoding="utf-8")
print("written", OUT / "coaching_view.html")
