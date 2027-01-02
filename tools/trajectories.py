"""Draw the line graphics on the site from trajectories sampled with HMC-Research.

usage: python tools/trajectories.py /path/to/HMC-Research/CHMC      (HMC-Research environment)

phase.svg   One HMC chain on the Gaussian mixture target (gen_ham_gmm_pdf). Each line is the
            trajectory from one state of the chain, in phase space: position up, momentum across.
banana.svg  Trajectories on log_banana from neighbouring starting points with equal momentum.
fourpeaks.svg       The same on fourpeaks, with y stretched.
funnel.svg          A tilted row of starting points released from rest on neals_funnel_logpdf.
lotka_volterra.svg  Log hare population over 11 years, one line for each stop along a trajectory on the
                    log prior of the Lotka-Volterra rates and starting populations.
Every trajectory is integrated with the average vector field method (gen_AVF_FPI_T).
"""
import sys
from pathlib import Path
sys.path.insert(0, sys.argv[1])
import jax; jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp, jax.random as jr, numpy as np
from datatypes import QP, IntegratorConfig
from hamiltonian import gen_ham_gmm_pdf, logpdf_hamiltonian, standard_hamiltonian
from integrator import gen_AVF_FPI_T
from target import fourpeaks, log_banana, neals_funnel_logpdf

OUT = Path(__file__).resolve().parents[1] / "static" / "images"

def flow(H, tau, T):
    cfg = IntegratorConfig(τ=tau, T=T, N=int(round(T / tau)), tol=1e-12, max_iter=200, n_pts=6, debug=True)
    return gen_AVF_FPI_T(jax.grad(H), cfg)

def trajectories(H, Z0, tau, T):
    f = flow(H, tau, T)
    L = jnp.concatenate([Z0[:, None], jax.jit(jax.vmap(lambda z: f(QP(z))[1].x))(Z0)], 1)
    E = jax.vmap(jax.vmap(lambda z: H(QP(z))))(L)
    drift = float(jnp.abs(E - E[:, :1]).max())
    assert drift < 1e-8, f"energy drift {drift:.1e}: do not draw these"
    return np.asarray(L), drift

def one_period(z):
    """Cut a closed orbit where it first returns to its start."""
    s = np.ptp(z, axis=0) + 1e-12
    d = np.linalg.norm((z - z[0]) / s, axis=1)
    away = np.argmax(d > 0.25)
    back = away + np.argmax((d[away:-1] < 0.05) & (d[away:-1] <= d[away + 1:])) if away else 0
    return (np.vstack([z[:back + 1], z[:1]]), True) if back > away else (z, False)

def simplify(p, tol):
    """Ramer-Douglas-Peucker."""
    if len(p) < 3: return p
    a, b = p[0], p[-1]; n = b - a; L = np.hypot(*n)
    d = np.abs(n[0] * (p[:, 1] - a[1]) - n[1] * (p[:, 0] - a[0])) / L if L > 1e-9 else np.hypot(*(p - a).T)
    i = int(d.argmax())
    return np.vstack([simplify(p[:i + 1], tol)[:-1], simplify(p[i:], tol)]) if d[i] > tol else np.array([a, b])

def row(a, b, p, n=90):
    """n starting points evenly spaced from a to b, all with momentum p."""
    t = jnp.linspace(0, 1, n)[:, None]
    return jnp.concatenate([jnp.array(a) * (1 - t) + jnp.array(b) * t, jnp.tile(jnp.array(p), (n, 1))], 1)

def fit(xy, w, h, turn=0):
    """Turn by `turn` degrees and centre on a w x h canvas, equal axes, y up."""
    c, s = np.cos(np.radians(turn)), np.sin(np.radians(turn))
    xy = xy @ np.array([[c, s], [-s, c]]); lo, hi = xy.min((0, 1)), xy.max((0, 1))
    return ((xy - (lo + hi) / 2) * [1, -1]) * 0.94 * min(w / (hi - lo)[0], h / (hi - lo)[1]) + [w / 2, h / 2]

def svg(name, lines, w, h, title):
    d = "".join("M" + "L".join(f"{x:.1f} {y:.1f}" for x, y in simplify(p, 0.12)) for p in lines)
    (OUT / name).write_text(f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" preserveAspectRatio="xMidYMid slice"><title>{title}</title><path d="{d}" fill="none" stroke="#777" stroke-width="1" stroke-linejoin="round" vector-effect="non-scaling-stroke"/></svg>\n')
    print(name, len(lines), "lines,", (OUT / name).stat().st_size // 1024, "KB")

# Gaussian mixture, phase space
H = gen_ham_gmm_pdf(); f = flow(H, 0.01, 0.5)
def draw(q, key):
    kp, ku = jr.split(key)
    z0 = QP(jnp.concatenate([q, jr.normal(kp, (1,))])); z1 = f(z0)[0]
    return jnp.where(jr.uniform(ku) < jnp.exp(H(z0) - H(z1)), z1.q, q), z0.x
chain = jax.lax.scan(draw, jnp.array([-0.5]), jr.split(jr.PRNGKey(3), 750))[1][100::10]
L, drift = trajectories(H, chain, 0.005, 8.0)
W, Ht = 400, 720
q0, q1, pm = -1.0, 0.78, 2.75                      # window: the outermost orbits run off the edge
svg("phase.svg", [np.stack([W / 2 + z[:, 1] / pm * W / 2, Ht * (q1 - z[:, 0]) / (q1 - q0)], 1) for z in (one_period(l)[0] for l in L)],
    W, Ht, "Sampled Hamiltonian trajectories on a Gaussian mixture, in phase space")
print("  energy drift %.1e" % drift)

# Banana, position space
H = logpdf_hamiltonian(log_banana, None); s = jnp.linspace(-1, 1, 80)
Z0 = jnp.stack([3 + 1.7 * s, 3.2 + 1.6 * s**2, 0 * s + 0.6, 0 * s + 1.2], 1)
L, drift = trajectories(H, Z0, 0.01, 2.4)
W, Ht = 640, 360
svg("banana.svg", [np.stack([(z[:, 0] - 1.15) / (4.8 - 1.15) * W, Ht * (5.0 - z[:, 1]) / (5.0 - 5.0 + (4.8 - 1.15) * Ht / W)], 1) for z in L],
    W, Ht, "Hamiltonian trajectories on a banana-shaped target")
print("  energy drift %.1e" % drift)

# Four peaks, position space
L, drift = trajectories(standard_hamiltonian(fourpeaks, None), row((-1.4, 2.0), (2.0, -1.4), (1.0, 1.0)), 0.01, 2.6)
svg("fourpeaks.svg", fit(L[..., :2] * [1, 1.4565], 440, 640), 440, 640, "Hamiltonian trajectories pushed across four peaks")
print("  energy drift %.1e" % drift)

# Neal's funnel, position space (x across, log-scale y up)
L, drift = trajectories(logpdf_hamiltonian(neals_funnel_logpdf, None), row((1.0, -4.0), (5.0, 5.0), (0.0, 0.0)), 2e-3, 6.0)
svg("funnel.svg", fit(L[..., [1, 0]], 400, 720, 27), 400, 720, "Hamiltonian trajectories released from rest in Neal's funnel")
print("  energy drift %.1e" % drift)

# Lotka-Volterra along a log prior trajectory. q = log(alpha, beta, gamma, delta, hare0, lynx0), with
# priors N(1, .5^2), N(.05, .05^2), N(1, .5^2), N(.05, .05^2) on the rates and N(log 10, 1) on the log starts
mean, sd = jnp.array([1.0, 0.05, 1.0, 0.05]), jnp.array([0.5, 0.05, 0.5, 0.05])
def log_prior(q):
    return -0.5 * jnp.sum(((jnp.exp(q[:4]) - mean) / sd) ** 2) - 0.5 * jnp.sum((q[4:] - jnp.log(10.0)) ** 2) + jnp.sum(q[:4])
mode = jnp.concatenate([jnp.log((mean + jnp.sqrt(mean**2 + 4 * sd**2)) / 2), jnp.log(jnp.array([10.0, 10.0]))])
push = jnp.array([0.2, -1.0, -0.3, -1.1, 0.6, -1.4])
P, drift = trajectories(logpdf_hamiltonian(log_prior, None), jnp.concatenate([mode, push])[None], 1.8e-3, 3.6)
print("log prior trajectory\n  energy drift %.1e" % drift)
P = jnp.array(P[0, np.linspace(0, 2000, 72).astype(int), :6])
# In log populations the system is Hamiltonian: q = [log lynx, a, b, c, d], p = [log hare, ...]. The rates
# are carried along as constants so that every line has its own; their partner momenta mean nothing.
def H(z):
    (v, a, b, c, d), u = z.q, z.p[0]
    return d * jnp.exp(u) - c * u + b * jnp.exp(v) - a * v
L, drift = trajectories(H, jnp.concatenate([P[:, 5:], jnp.exp(P[:, :4]), P[:, 4:5], jnp.zeros((72, 4))], 1), 0.01, 11.0)
u = L[..., 5]; W, Ht = 900, 600
svg("lotka_volterra.svg", [np.stack([np.linspace(0, W, len(l)), 580 - 560 * (l - u.min()) / np.ptp(u)], 1) for l in u],
    W, Ht, "Lotka-Volterra hare populations along a trajectory of the log prior")
print("  energy drift %.1e" % drift)
