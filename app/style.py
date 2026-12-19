"""Control-room look for the model-health dashboard: deep navy, one amber accent, status shapes plus colour.

Pure CSS and inline SVG, no network calls. The hero ring turns slowly and stops for reduced-motion users.
"""
import math

NAVY, SURFACE, TEXT, MUTED, AMBER, GRID = "#0b1626", "#12243b", "#e8eef6", "#9db0c6", "#f2a93b", "#24405f"
GOOD, WARN, BAD = "#3ecfb0", "#f2a93b", "#ff6b6b"

CSS = f"""
<style>
.block-container {{ max-width: 1280px; padding-top: 1.2rem; padding-bottom: 4rem; }}
header[data-testid="stHeader"] {{ background: transparent; }}
:focus-visible {{ outline: 2px solid {AMBER} !important; outline-offset: 2px; }}
.hero {{ display:flex; align-items:center; justify-content:space-between; gap:2rem; flex-wrap:wrap; padding:1.6rem 1.8rem;
  margin-bottom:1.1rem; border:1px solid {GRID}; border-radius:18px;
  background: radial-gradient(120% 140% at 85% 0%, #1b3a5f 0%, {SURFACE} 45%, {NAVY} 100%); }}
.hero > div:first-child {{ flex:1 1 20rem; min-width:0; }}
.hero .kicker {{ color:{AMBER}; font-size:.78rem; letter-spacing:.18em; text-transform:uppercase; font-weight:600; }}
.hero .h {{ color:{TEXT}; font-weight:700; margin:.35rem 0 .5rem; font-size:clamp(1.9rem,4.2vw,3rem); line-height:1.05; letter-spacing:-.01em; }}
.hero .h span {{ color:{AMBER}; }}
.hero p {{ margin:0; color:{MUTED}; max-width:46rem; line-height:1.5; }}
.hero .note {{ margin-top:.7rem; font-size:.82rem; color:{MUTED}; border-left:3px solid {AMBER}; padding-left:.7rem; }}
.stage {{ perspective:900px; width:170px; height:170px; flex:0 0 auto; }}
.ring {{ width:100%; height:100%; transform:rotateY(-20deg) rotateX(9deg); filter:drop-shadow(0 14px 22px rgba(0,0,0,.55)); }}
.ring .orbit {{ transform-origin:100px 100px; animation:spin 60s linear infinite; }}
@keyframes spin {{ to {{ transform:rotate(360deg); }} }}
@media (prefers-reduced-motion: reduce) {{ .ring .orbit {{ animation:none; }} }}
.strip {{ display:grid; grid-template-columns:repeat(auto-fit,minmax(170px,1fr)); gap:.8rem; margin:0 0 1.2rem; }}
.kpi {{ background:{SURFACE}; border:1px solid {GRID}; border-top:4px solid var(--c,{MUTED}); border-radius:12px; padding:.85rem 1rem .8rem; position:relative; }}
.kpi .idx {{ position:absolute; right:.8rem; top:.7rem; font-size:.7rem; color:{MUTED}; letter-spacing:.08em; }}
.kpi .lab {{ padding-right:3rem; font-size:.78rem; text-transform:uppercase; letter-spacing:.1em; color:{MUTED}; }}
.kpi .num {{ font-size:2.2rem; font-weight:700; line-height:1.1; color:var(--c,{TEXT}); font-variant-numeric:tabular-nums; }}
.kpi .sub {{ font-size:.8rem; color:{MUTED}; }}
button[data-baseweb="tab"] {{ font-size:1rem; padding:.7rem 1rem; }}
[data-testid="stDataFrame"] {{ border:1px solid {GRID}; border-radius:12px; overflow:hidden; }}
.honest {{ background:{SURFACE}; border:1px solid {GRID}; border-left:4px solid {AMBER}; border-radius:10px; padding:.8rem 1rem; color:{MUTED}; margin:.4rem 0 1rem; }}
.honest b {{ color:{TEXT}; }}
@media (max-width:640px) {{ .hero {{ padding:1.1rem; justify-content:center; }} .stage {{ width:120px; height:120px; margin:0 auto; }} .kpi .num {{ font-size:1.8rem; }} }}
</style>
"""


def hero_html():
    nodes = "".join(
        f'<circle cx="{100 + r * math.cos(math.radians(a)):.1f}" cy="{100 + r * math.sin(math.radians(a)):.1f}" r="{3.2 if r > 60 else 2.4}" fill="{AMBER}"/>'
        for r, angles in ((88, range(0, 360, 40)), (62, range(20, 380, 60)), (36, range(0, 360, 90))) for a in angles)
    rings = "".join(f'<circle cx="100" cy="100" r="{r}" fill="none" stroke="{GRID}" stroke-width="1"/>' for r in (36, 62, 88))
    svg = (f'<svg class="ring" viewBox="0 0 200 200" aria-hidden="true" focusable="false"><circle cx="100" cy="100" r="100" fill="#0e1d31"/>'
           f'{rings}<g class="orbit">{nodes}</g><path d="M82 108 L100 90 L118 108 V124 H82 Z" fill="#0b1626" stroke="{AMBER}" stroke-width="2"/>'
           f'<circle cx="100" cy="110" r="4" fill="{AMBER}"/></svg>')
    return ('<section class="hero" aria-label="Dashboard overview"><div><div class="kicker">Smart-home predictive intelligence</div>'
            '<div class="h" role="heading" aria-level="1">Intuitive <span>Home</span> model health</div>'
            '<p>Device events in over MQTT, a Parquet data lake, forecasts that anticipate who is home, anomaly alarms, '
            'a learned climate policy and an agent with memory. This page is the health check on all of it.</p>'
            '<div class="note">All data is simulated and labelled so. A portfolio demo, not affiliated with any company.</div></div>'
            f'<div class="stage">{svg}</div></section>')


def kpi_strip(items):
    """items: (label, value, sub, colour)."""
    cards = [f'<div class="kpi" style="--c:{c}"><span class="idx">{i:02d}/{len(items):02d}</span><div class="lab">{l}</div>'
             f'<div class="num">{v}</div><div class="sub">{s}</div></div>' for i, (l, v, s, c) in enumerate(items, 1)]
    return f'<div class="strip" role="group" aria-label="Key numbers">{"".join(cards)}</div>'


def style_fig(fig, height=330):
    fig.update_layout(template="plotly_dark", paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", height=height,
                      font=dict(color=TEXT, size=13), margin=dict(l=10, r=10, t=10, b=10),
                      legend=dict(orientation="h", y=1.12, x=0, bgcolor="rgba(0,0,0,0)"))
    fig.update_xaxes(gridcolor=GRID, zerolinecolor=GRID)
    fig.update_yaxes(gridcolor=GRID, zerolinecolor=GRID)
    return fig
