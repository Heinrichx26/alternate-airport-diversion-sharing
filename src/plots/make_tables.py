"""Write LaTeX tables from saved results; no experiment is rerun."""
import json
import os

import pandas as pd

from common import RES, ROOT

OUT = os.path.join(ROOT, "tables")
os.makedirs(OUT, exist_ok=True)
est = json.load(open(os.path.join(RES, "congestion", "estimates.json"), encoding="utf-8"))
summ = pd.read_csv(os.path.join(RES, "allocation_summary.csv"))


def cell(block, key, scale=1.0, digits=3, bold=False):
    if key not in block:
        return "", ""
    c, s = block[key]["coef"] * scale, block[key]["se"] * scale
    text = f"{c:.{digits}f}".replace("-", "$-$")
    return (f"\\textbf{{{text}}}" if bold else text), f"({s:.{digits}f})"


def write(name, lines):
    with open(os.path.join(OUT, name), "w", encoding="utf-8", newline="\n") as handle:
        handle.write("\n".join(lines) + "\n")


cols = [est["event_fe"], est["event_alt_fe"], est["small_alternates"], est["placebo"]]
rows = [("log_load", "$\\ln(1+n_i)$"), ("load_x_small", "$\\ln(1+n_i)\\times$ small alternate"),
        ("log_placebo", "$\\ln(1+n_i)$ previous day (placebo)"), ("present", "Carrier present"),
        ("log_ops", "$\\ln(1+o_i)$")]
lines = ["\\begin{tabular}{lcccc}", "\\toprule", " & (1) & (2) & (3) & (4)\\\\", "\\midrule"]
for key, label in rows:
    coefs, ses = [], []
    for j, block in enumerate(cols):
        bold = (key == "log_load" and j == 1) or key == "log_placebo"
        c, s = cell(block, key, bold=bold)
        coefs.append(c)
        ses.append(s)
    lines += [label + " & " + " & ".join(coefs) + "\\\\", " & " + " & ".join(ses) + "\\\\"]
lines += ["\\midrule", "Event effects & Yes & Yes & Yes & Yes\\\\", "Alternate-airport effects & No & Yes & Yes & Yes\\\\",
          "Flights & " + " & ".join(f"{b['n']:,}" for b in cols) + "\\\\", "\\bottomrule", "\\end{tabular}"]
write("tab_ground.tex", lines)

labels = ["Load 1", "Load 2--3", "Load 4--7", "Load $\\ge$8", "Carrier present", "$\\ln(1+o_i)$"]
keys = ["load_b0", "load_b1", "load_b2", "load_b3", "present", "log_ops"]
lines = ["\\begin{tabular}{lcc}", "\\toprule", " & Longest period $\\ge$2 h & Longest period $\\ge$3 h\\\\", "\\midrule"]
for key, label in zip(keys, labels):
    parts = []
    for outcome in ["risk_tarmac_2h", "risk_tarmac_3h"]:
        bold = outcome == "risk_tarmac_2h" and key in ("load_b2", "load_b3")
        c, s = cell(est[outcome], key, scale=100, digits=2, bold=bold)
        parts.append(f"{c} {s}")
    lines.append(label + " & " + " & ".join(parts) + "\\\\")
lines += ["\\midrule", "Mean of outcome (\\%) & " + " & ".join(f"{100 * est[o]['base_rate']:.2f}" for o in
                                                               ["risk_tarmac_2h", "risk_tarmac_3h"]) + "\\\\",
          f"Flights & {est['risk_tarmac_2h']['n']:,} & {est['risk_tarmac_3h']['n']:,}\\\\", "\\bottomrule", "\\end{tabular}"]
write("tab_risk.tex", lines)

main = summ[summ.setting == "main"].set_index("metric")
alloc = json.load(open(os.path.join(RES, "alloc_main", "summary.json"), encoding="utf-8"))


def pct(metric, ci=True, bold=False, table=main):
    r = table.loc[metric]
    text = f"{100 * r.estimate:+.1f}".replace("-", "$-$").replace("+", "$+$")
    if bold:
        text = f"\\textbf{{{text}}}"
    if ci:
        text += f" [{100 * r.lo95:.1f}, {100 * r.hi95:.1f}]".replace("-", "$-$")
    return text


policies = [("Observed", "observed"), ("Shared load information", "informed"),
            ("Acceptance cap $K=3$", "cap3"), ("Acceptance cap $K=4$", "cap4"), ("Acceptance cap $K=6$", "cap6"),
            ("Shared information, cap $K=4$", "infcap4"), ("Priced, $\\lambda=240$", "priced240"),
            ("Priced, $\\lambda=600$", "priced600"), ("Priced, $\\lambda=1{,}200$", "priced1200"),
            ("Priced, $\\lambda=3{,}000$", "priced3000")]
bold_time = {"priced1200", "priced3000"}
bold_risk = {"informed", "cap4", "priced1200", "priced3000"}
lines = ["\\begin{tabular}{lccccc}", "\\toprule",
         "Rule & Total time & Risk $R$ & Flying & Moved & Peak\\\\", "\\midrule"]
for label, key in policies:
    if key == "observed":
        lines.append(f"{label} & 0 & 0 & 0 & 0 & {alloc['observed_peak_median']:.0f}/{alloc['observed_peak_p90']:.0f}\\\\")
        continue
    lines.append(" & ".join([label, pct(f"{key}_total_change", bold=key in bold_time),
                             pct(f"{key}_tarmac_change", bold=key in bold_risk),
                             pct(f"{key}_fly_change", ci=False),
                             f"{100 * main.loc[f'{key}_moved_share'].estimate:.1f}",
                             f"{alloc[key + '_peak_median']:.0f}/{alloc[key + '_peak_p90']:.0f}"]) + "\\\\")
lines += ["\\bottomrule", "\\end{tabular}"]
write("tab_policy.tex", lines)

settings = [("Main setting", "main"), ("Elasticity $-2$ s.e.", "beta_lo"), ("Elasticity $+2$ s.e.", "beta_hi"),
            ("Wider candidate set", "cand_history"), ("Events with $\\ge$5 flights", "min5"),
            ("Response within event and alternate", "within")]
lines = ["\\begin{tabular}{lccccccc}", "\\toprule",
         " & & \\multicolumn{2}{c}{Shared information} & \\multicolumn{2}{c}{Cap $K=4$} & \\multicolumn{2}{c}{Priced, $\\lambda=1{,}200$}\\\\",
         "\\cmidrule(lr){3-4}\\cmidrule(lr){5-6}\\cmidrule(lr){7-8}",
         "Setting & Load share & Time & Risk & Time & Risk & Time & Risk\\\\", "\\midrule"]
for label, key in settings:
    tab = summ[summ.setting == key].set_index("metric")
    vals = [f"{100 * tab.loc['attributable_share'].estimate:.1f}"]
    for pol in ["informed", "cap4", "priced1200"]:
        for m in ["total", "tarmac"]:
            vals.append(pct(f"{pol}_{m}_change", ci=False, table=tab, bold=(pol == "priced1200")))
    lines.append(label + " & " + " & ".join(vals) + "\\\\")
lines += ["\\bottomrule", "\\end{tabular}"]
write("tab_sens.tex", lines)
bench = pd.read_csv(os.path.join(RES, "benchmark_summary.csv")).set_index(["rule", "metric"])


def bpct(rule, metric, bold=False):
    r = bench.loc[(rule, metric)]
    text = f"{100 * r.estimate:+.1f}".replace("-", "$-$").replace("+", "$+$")
    if bold:
        text = f"\\textbf{{{text}}}"
    return text + f" [{100 * r.lo95:.1f}, {100 * r.hi95:.1f}]".replace("-", "$-$")


rows = [("Static ranking", "static"), ("Least-loaded choice", "leastload"),
        ("Capacity-limited assignment, $K=4$", "central4"), ("Shared load information", "informed"),
        ("Exact optimum, $\\lambda=0$", "opt0"), ("Priced acceptance, $\\lambda=1{,}200$", "priced1200"),
        ("Exact optimum, $\\lambda=1{,}200$", "opt1200"), ("Priced acceptance, $\\lambda=3{,}000$", "priced3000"),
        ("Exact optimum, $\\lambda=3{,}000$", "opt3000")]
bold = {"priced1200", "priced3000"}
lines = ["\\begin{tabular}{lcccc}", "\\toprule", "Rule & Total time & Risk $R$ & Moved & Peak\\\\", "\\midrule"]
for label, key in rows:
    lines.append(" & ".join([label, bpct(key, "total", key in bold), bpct(key, "tarmac", key in bold),
                             f"{100 * bench.loc[(key, 'moved')].estimate:.1f}",
                             f"{bench.loc[(key, 'peak_median')].estimate:.0f}/{bench.loc[(key, 'peak_p90')].estimate:.0f}"]) + "\\\\")
lines += ["\\bottomrule", "\\end{tabular}"]
write("tab_bench.tex", lines)
size = pd.read_csv(os.path.join(RES, "benchmark_by_size.csv"))
lines = ["\\begin{tabular}{lrrcccccc}", "\\toprule",
         " & & & \\multicolumn{2}{c}{$\\lambda=0$} & \\multicolumn{2}{c}{$\\lambda=1{,}200$} & \\multicolumn{2}{c}{$\\lambda=3{,}000$}\\\\",
         "\\cmidrule(lr){4-5}\\cmidrule(lr){6-7}\\cmidrule(lr){8-9}",
         "Flights per event & Events & Flights & Solved & Gap & Solved & Gap & Solved & Gap\\\\", "\\midrule"]
for _, r in size.iterrows():
    vals = [r["size"], f"{r.events:,}", f"{r.flights:,}"]
    for lam in [0, 1200, 3000]:
        vals += [f"{100 * r[f'opt{lam}_solved']:.0f}", f"{100 * r[f'opt{lam}_gap']:.2f}"]
    lines.append(" & ".join(vals) + "\\\\")
lines += ["\\bottomrule", "\\end{tabular}"]
write("tab_bench_size.tex", lines)
rob = json.load(open(os.path.join(RES, "robustness", "estimates.json"), encoding="utf-8"))
gkeys = ["ground_main", "ground_timing", "ground_event_alt", "ground_2024", "ground_2025"]
rkeys = ["risk_main", "risk_timing", "risk_event_alt", "risk_2024", "risk_2025"]
lines = ["\\begin{tabular}{lccccc}", "\\toprule",
         " & (1) Main & (2) Timing & (3) Event $\\times$ alternate & (4) 2024 & (5) 2025\\\\", "\\midrule",
         "\\multicolumn{6}{l}{Log total tarmac time}\\\\"]
c, s = zip(*[cell(rob[k], "log_load", bold=True) for k in gkeys])
lines += ["$\\ln(1+n_i)$ & " + " & ".join(c) + "\\\\", " & " + " & ".join(s) + "\\\\", "\\midrule",
          "\\multicolumn{6}{l}{Longest tarmac period $\\ge$2 h (pp)}\\\\"]
for key, label in zip(["load_b0", "load_b1", "load_b2", "load_b3"], ["Load 1", "Load 2--3", "Load 4--7", "Load $\\ge$8"]):
    parts = [cell(rob[k], key, scale=100, digits=2, bold=key == "load_b3") for k in rkeys]
    lines.append(label + " & " + " & ".join(f"{a} {b}" for a, b in parts) + "\\\\")
lines += ["\\midrule", "Flights & " + " & ".join(f"{rob[k]['n']:,}" for k in gkeys) + "\\\\", "\\bottomrule", "\\end{tabular}"]
write("tab_ident.tex", lines)

rel = pd.read_csv(os.path.join(RES, "reliability_metrics.csv")).set_index(["rule", "metric"])
rows = [("Observed", "observed"), ("Static ranking", "static"), ("Least-loaded choice", "leastload"),
        ("Capacity-limited assignment, $K=4$", "central4"), ("Acceptance cap $K=4$", "cap4"),
        ("Shared load information", "informed"), ("Exact optimum, $\\lambda=0$", "opt0"),
        ("Priced acceptance, $\\lambda=1{,}200$", "priced1200"), ("Exact optimum, $\\lambda=1{,}200$", "opt1200"),
        ("Priced acceptance, $\\lambda=3{,}000$", "priced3000"), ("Exact optimum, $\\lambda=3{,}000$", "opt3000")]


def rcell(rule, metric, scale, digits, bold):
    r = rel.loc[(rule, metric)]
    text = f"{scale * r.estimate:.{digits}f}"
    if bold:
        text = f"\\textbf{{{text}}}"
    return text + f" [{scale * r.lo95:.{digits}f}, {scale * r.hi95:.{digits}f}]"


lines = ["\\begin{tabular}{lccc}", "\\toprule",
         "Rule & $P_{\\ge 1}$ (\\%) & $\\mathrm{CVaR}_{0.9}(R_e)$ & Events with $R_e\\ge0.5$ (\\%)\\\\", "\\midrule"]
for label, key in rows:
    b = key in {"priced1200", "priced3000"}
    lines.append(" & ".join([label, rcell(key, "p_any", 100, 1, b), rcell(key, "cvar90", 1, 2, b),
                             f"{100 * rel.loc[(key, 'share_ge_half')].estimate:.1f}"]) + "\\\\")
lines += ["\\bottomrule", "\\end{tabular}"]
write("tab_rel.tex", lines)
print("tables written")
