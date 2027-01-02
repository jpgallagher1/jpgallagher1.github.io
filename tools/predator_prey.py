"""Draw static/images/predator-prey.svg: Hudson Bay pelt counts with fitted Lotka-Volterra trajectories.

    python tools/predator_prey.py "/path/to/Phys 281/final_proj/scripts"

Reads hudson-bay-lynx-hare.csv and hmc_samples.npz (2,000 leapfrog HMC draws) from that folder and solves the
model with its own RK4 code. The bands are pointwise 50% and 90% credible intervals of the latent trajectories:
they leave out measurement noise, so they are not posterior predictive intervals.
"""
import sys
from pathlib import Path

import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp
import numpy as np

SRC = Path(sys.argv[1])
sys.path.insert(0, str(SRC))
from hmc.lv_funcs import NN, dt_fine, gen_lv_model, gen_rk45

year, lynx, hare = np.loadtxt(SRC / "hudson-bay-lynx-hare.csv", delimiter=",", skiprows=3).T
q = jnp.asarray(np.load(SRC / "hmc_samples.npz")["q"])      # log(alpha, beta, gamma, delta, s_u, s_v, hare0, lynx0)

@jax.jit
@jax.vmap
def solve(theta):
    rk = gen_rk45(gen_lv_model(jnp.concatenate([jnp.exp(theta[:4]), theta[4:6]])), dt_fine, traj=True)
    z0 = jnp.exp(theta[6:])
    return jnp.vstack([z0, jax.lax.scan(rk, (0.0, z0), None, length=NN)[1][1]])

lo90, lo50, mid, hi50, hi90 = np.percentile(np.asarray(solve(q)), [5, 25, 50, 75, 95], axis=0)   # each (time, [hare, lynx])
t = 1900 + np.arange(NN + 1) * dt_fine

W, H, LEFT, RIGHT, TOP, PANEL, GAP, YMAX = 440, 372, 34, 8, 52, 132, 32, 90
X = lambda v: LEFT + (np.asarray(v) - 1900) / 20 * (W - LEFT - RIGHT)
pts = lambda x, y: " ".join(f"{a:.1f},{b:.1f}" for a, b in zip(x, y))
INK, MUTED, GRID, BG = "#ececec", "#a0a0a0", "#2a2c33", "#14151a"
out = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}" font-family="system-ui,-apple-system,Segoe UI,Roboto,sans-serif" font-size="13" fill="{MUTED}">',
       "<title>Hudson Bay hare and lynx pelts, 1900 to 1920, with fitted Lotka-Volterra trajectories</title>",
       f'<circle cx="6" cy="10" r="4" fill="{INK}"/><text x="16" y="14.5">Observed</text>',
       f'<path d="M88 10h20" stroke="{MUTED}" stroke-width="2"/><text x="114" y="14.5">Median</text>',
       f'<rect x="174" y="4" width="18" height="12" rx="2" fill="{MUTED}" opacity=".6"/><text x="198" y="14.5">50%</text>',
       f'<rect x="236" y="4" width="18" height="12" rx="2" fill="{MUTED}" opacity=".28"/><text x="260" y="14.5">90% credible band</text>']
for k, (name, obs, hue) in enumerate([("Hare", hare, "#e76624"), ("Lynx", lynx, "#338ced")]):
    base = TOP + PANEL + k * (PANEL + GAP)
    Y = lambda v: base - np.asarray(v) / YMAX * PANEL
    for v in (0, 40, 80):
        out.append(f'<path d="M{LEFT} {Y(v):.1f}H{W - RIGHT}" stroke="{GRID}"/><text x="{LEFT - 7}" y="{Y(v) + 4.5:.1f}" text-anchor="end">{v}</text>')
    out.append(f'<text x="{LEFT}" y="{base - PANEL - 6:.1f}"><tspan fill="{INK}" font-weight="600">{name}</tspan>, pelts (thousands)</text>')
    for lo, hi, op in ((lo90, hi90, 0.25), (lo50, hi50, 0.4)):
        s = slice(None, None, 2)
        out.append(f'<polygon points="{pts(X(t[s]), Y(hi[s, k]))} {pts(X(t[s])[::-1], Y(lo[s, k])[::-1])}" fill="{hue}" opacity="{op}"/>')
    out.append(f'<polyline points="{pts(X(t[::2]), Y(mid[::2, k]))}" fill="none" stroke="{hue}" stroke-width="2" stroke-linejoin="round"/>')
    out += [f'<circle cx="{X(a):.1f}" cy="{Y(b):.1f}" r="4" fill="{INK}" stroke="{BG}" stroke-width="1.5"/>' for a, b in zip(year, obs)]
for v in range(1900, 1921, 5):
    out.append(f'<text x="{X(v):.1f}" y="{base + 19}" text-anchor="{"end" if v == 1920 else "middle"}">{v}</text>')
out.append("</svg>")
dest = Path(__file__).resolve().parents[1] / "static/images/predator-prey.svg"
dest.write_text("\n".join(out) + "\n")
for k, (name, obs) in enumerate([("hare", hare), ("lynx", lynx)]):
    i = np.round((year - 1900) / dt_fine).astype(int)
    print(f"{name}: {np.mean((obs >= lo90[i, k]) & (obs <= hi90[i, k])):.0%} of observations inside the 90% band, highest band value {hi90[:, k].max():.1f}")
print(dest.name, f"{dest.stat().st_size / 1024:.0f} KB")
