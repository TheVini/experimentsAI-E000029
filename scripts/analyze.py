"""Pre-registered analysis: results/final/*.json -> results/summary.{json,md}, results/penalty.png.
Penalty(opt, w) = mean test loss of tern_opt_dw minus that of fp_opt_dw (nats/char). Slope S_opt = least-squares slope of penalty on log2(width) over the 4 widths.
Primary: S_muon - S_adamw (H1: < 0, i.e. the penalty falls faster with width under Muon), 95% percentile bootstrap CI (10 000 resamples of the 10 seeds within each of the 16 cells).
Secondary (Holm over 2): S_adamw < 0 and S_muon < 0 (95% bootstrap CI upper limit < 0). Per-width penalty differences Muon - AdamW are reported with Welch-free bootstrap CIs."""
import json
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
SP = yaml.safe_load(open(ROOT / "configs" / "search_space.yaml", encoding="utf-8"))
W = SP["widths"]; OPT = ["adamw", "muon"]; X = np.log2(W); NB = 10000
rng = np.random.default_rng(29)


def load(arm, key="loss"):
    return np.array([json.loads(p.read_text(encoding="utf-8"))[key] for p in sorted((RES / "final").glob(f"{arm}_seed*.json"))])


def slope(pen):
    return np.polyfit(X, pen, 1)[0]


def main():
    cell = {(f, o, w): load(f"{f}_{o}_d{w}") for f in ("fp", "tern") for o in OPT for w in W}
    secs = {(f, o, w): load(f"{f}_{o}_d{w}", "train_seconds").mean() for f in ("fp", "tern") for o in OPT for w in W}
    boots = {k: rng.choice(v, size=(NB, len(v)), replace=True).mean(axis=1) for k, v in cell.items()}
    out = {"cells": {}, "penalty": {}, "slope": {}}
    lines = ["# E000029 results", "", "| Width | Optimizer | fp loss | ternary loss | penalty (95% CI) | penalty / fp loss |", "|---|---|---|---|---|---|"]
    pen_b = {}
    for o in OPT:
        for w in W:
            pb = boots[("tern", o, w)] - boots[("fp", o, w)]
            pen_b[(o, w)] = pb
            p = cell[("tern", o, w)].mean() - cell[("fp", o, w)].mean()
            lo, hi = np.percentile(pb, [2.5, 97.5])
            fpm = cell[("fp", o, w)].mean()
            out["penalty"][f"{o}_d{w}"] = {"fp": float(fpm), "tern": float(cell[("tern", o, w)].mean()), "penalty": float(p), "ci95": [float(lo), float(hi)], "rel": float(p / fpm),
                                           "fp_std": float(cell[("fp", o, w)].std(ddof=1)), "tern_std": float(cell[("tern", o, w)].std(ddof=1))}
            lines.append(f"| {w} | {o} | {fpm:.4f} | {cell[('tern', o, w)].mean():.4f} | {p:+.4f} [{lo:+.4f}, {hi:+.4f}] | {100 * p / fpm:+.1f}% |")
    sl = {}
    for o in OPT:
        sb = np.array([np.polyfit(X, [pen_b[(o, w)][i] for w in W], 1)[0] for i in range(NB)])
        s = slope([out["penalty"][f"{o}_d{w}"]["penalty"] for w in W])
        sl[o] = (s, sb)
        lo, hi = np.percentile(sb, [2.5, 97.5])
        out["slope"][o] = {"slope": float(s), "ci95": [float(lo), float(hi)], "p_boot_one_sided": float((sb >= 0).mean()), "falls": bool(hi < 0)}
    db = sl["muon"][1] - sl["adamw"][1]
    d0 = sl["muon"][0] - sl["adamw"][0]
    lo, hi = np.percentile(db, [2.5, 97.5])
    out["primary"] = {"diff_slope": float(d0), "ci95": [float(lo), float(hi)], "h1_supported": bool(hi < 0)}
    ps = np.array([out["slope"][o]["p_boot_one_sided"] for o in OPT])
    order = np.argsort(ps); adj = np.empty(2); run = 0.0
    for r, i in enumerate(order):
        run = max(run, (2 - r) * ps[i]); adj[i] = min(1.0, run)
    for o, a in zip(OPT, adj):
        out["slope"][o]["p_holm"] = float(a)
    lines += ["", "## Primary: S_muon − S_adamw (slope of the ternary penalty per doubling of width)", "",
              f"S_adamw = {out['slope']['adamw']['slope']:+.4f}, S_muon = {out['slope']['muon']['slope']:+.4f} nats/char per doubling; difference {d0:+.4f} (95% bootstrap CI [{lo:+.4f}, {hi:+.4f}]); "
              f"H1 (difference < 0, CI upper limit below 0): **{'supported' if out['primary']['h1_supported'] else 'not supported'}**.",
              "", "## Secondary (Holm over 2): does the penalty fall with width?", "", "| Optimizer | slope per doubling (95% CI) | one-sided bootstrap p | p (Holm) | falls (CI < 0) |", "|---|---|---|---|---|"]
    for o in OPT:
        s = out["slope"][o]
        lines.append(f"| {o} | {s['slope']:+.4f} [{s['ci95'][0]:+.4f}, {s['ci95'][1]:+.4f}] | {s['p_boot_one_sided']:.4f} | {s['p_holm']:.4f} | {'yes' if s['falls'] else 'no'} |")
    # Muon - AdamW penalty difference per width
    lines += ["", "## Exploratory: penalty under Muon minus penalty under AdamW, per width", "", "| Width | difference (95% bootstrap CI) |", "|---|---|"]
    out["muon_minus_adamw"] = {}
    for w in W:
        dd = pen_b[("muon", w)] - pen_b[("adamw", w)]
        m = out["penalty"][f"muon_d{w}"]["penalty"] - out["penalty"][f"adamw_d{w}"]["penalty"]
        a, b = np.percentile(dd, [2.5, 97.5])
        out["muon_minus_adamw"][w] = {"diff": float(m), "ci95": [float(a), float(b)]}
        lines.append(f"| {w} | {m:+.4f} [{a:+.4f}, {b:+.4f}] |")
    lines += ["", "## Seconds per run (mean)", "", "| Width | fp_adamw | fp_muon | tern_adamw | tern_muon |", "|---|---|---|---|---|"]
    for w in W:
        lines.append(f"| {w} | " + " | ".join(f"{secs[(f, o, w)]:.0f}" for o in OPT for f in ("fp", "tern")).replace(" | ", " | ") + " |")
    dv = sum(int(load(f"{f}_{o}_d{w}", "diverged").sum()) for f in ("fp", "tern") for o in OPT for w in W)
    out["diverged_final"] = dv
    lines += ["", f"Diverged final runs: {dv}."]
    (RES / "summary.json").write_text(json.dumps(out, indent=1, default=float), encoding="utf-8")
    (RES / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(5, 3.5))
    for o in OPT:
        ax.plot(W, [out["penalty"][f"{o}_d{w}"]["penalty"] for w in W], marker="o", label=o)
    ax.set_xscale("log", base=2); ax.set_xlabel("d_model"); ax.set_ylabel("ternary penalty (nats/char)"); ax.legend()
    fig.tight_layout(); fig.savefig(RES / "penalty.png", dpi=150)


if __name__ == "__main__":
    main()
