"""LaTeX tables from results/ -> results/tables/*.tex"""
import json
from pathlib import Path

import pandas as pd

RES = Path(__file__).resolve().parents[1] / "results"
OUT = RES / "tables"
OUT.mkdir(exist_ok=True)

d = pd.read_csv(RES / "exp3_parallelm.csv")
c = pd.read_csv(RES / "exp3_cells.csv")
rows = []
for a, n in (("bpe", "BPE"), ("unigram", "Unigram"), ("superbpe", "SuperBPE")):
    m = d[d.algo == a].groupby("vocab")[["D1_bits_per_token", "U4_cv", "R1_share_lt_1bit"]].median()
    lo, hi = m.loc[8192], m.loc[81920]
    q = c[c.algo == a].Q1_pct_8k_to_82k
    rows.append(f"{n} & {lo.iloc[0]:.2f} $\\to$ {hi.iloc[0]:.2f} & {lo.iloc[1]:.2f} $\\to$ {hi.iloc[1]:.2f} & "
                f"{100*lo.iloc[2]:.0f} $\\to$ {100*hi.iloc[2]:.0f} & ${q.median():+.1f}$ \\\\")
(OUT / "tab_sweep.tex").write_text("\\begin{tabular}{lcccc}\n\\toprule\n & bits/token & CV & $<$1 bit (\\%) & "
    "$\\Delta$ sent.\\ bits (\\%) \\\\\n\\midrule\n" + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n")

t = json.loads((RES / "tests.json").read_text())
e2, e3 = t["exp2"], t["exp3"]
ci = lambda x: f"{x['est']:.2f} [{x['ci95'][0]:.2f}, {x['ci95'][1]:.2f}]".replace("-", "$-$")
p = lambda x: "$<$.001" if x < .001 else f"{x:.3f}".lstrip("0")
yn = lambda b: "yes" if b else "no"
a, b, r = e2["P2a_rho_U2_D1"], e2["P2b_slope"], e2["P2c_rho_CV_premium"]
L = [("P2a", "$\\rho$(variance, density) $\\geq .7$", ci(a), "--", yn(a["est"] >= .7)),
     ("P2b", "$-.5 <$ slope $< 0$", ci(b), "--", yn(b["ci95"][0] > -.5 and b["ci95"][1] < 0)),
     ("P2c", "$|\\rho$(CV, premium)$| < .3$", ci(r), "--", yn(abs(r["est"]) < .3))]
for k, s in (("P3a", "bits/token rises with $V$"), ("P3b", "best quality at $V \\leq$ 49k"),
             ("P3c", "CV falls with $V$")):
    x = e3[k]
    L.append((k, f"{s}, $\\geq${x['threshold']}/{x['n']}", f"{x['k']}/{x['n']}", p(x["p_holm"]), yn(x["supported"])))
x = e3["P3d"]
L.append(("P3d", "$\\Delta$CV coefficient $> 0$", f"${x['coef_dCV']:.1f}$", p(x["p_holm"]), yn(x["supported"])))
x = e3["P3e"]
L.append(("P3e", "SuperBPE denser, lower CV", f"{x['k']}/{x['n']}", p(x["p_holm"]), yn(x["supported"])))
(OUT / "tab_tests.tex").write_text("\\begin{tabular}{llccc}\n\\toprule\n & Prediction & Result & $p_{\\mathrm{Holm}}$ & "
    "Supported \\\\\n\\midrule\n" + "\n".join(" & ".join(i) + " \\\\" for i in L) + "\n\\bottomrule\n\\end{tabular}\n")

# Appendix: every pre-registered metric, Exp 1 (one row per language)
e1 = pd.read_csv(RES / "exp1_goldfish.csv").sort_values("flores")
cols = [("D1_bits_per_token", "D1", 2, 1), ("D2_bytes_per_token", "D2", 2, 1), ("D3_bits_per_byte", "D3", 2, 1),
        ("U1_within_var", "U1", 1, 1), ("U2_global_var", "U2", 1, 1), ("U3_local_var", "U3", 1, 1),
        ("U4_cv", "CV", 3, 1), ("T1_p95", "p95", 1, 1), ("T1_p99", "p99", 1, 1),
        ("T2_share_gt_log2V", "T2 (\\%)", 1, 100), ("T2_share_gt_10bits", "T2$_{10}$ (\\%)", 1, 100),
        ("R1_share_lt_1bit", "R1 (\\%)", 1, 100), ("token_premium", "Prem.", 2, 1)]
body = "\n".join(r.flores.replace("_", "\\_") + " & " + " & ".join(f"{s * r[k]:.{d}f}" for k, _, d, s in cols) + " \\\\"
                 for _, r in e1.iterrows())
(OUT / "tab_exp1_all.tex").write_text("\\begin{tabular}{l" + "r" * len(cols) + "}\n\\toprule\nLanguage & "
    + " & ".join(h for _, h, _, _ in cols) + " \\\\\n\\midrule\n" + body + "\n\\bottomrule\n\\end{tabular}\n")

# Appendix: every pre-registered metric, Exp 3 (median over languages, 8k -> 82k)
m = d[d.vocab.isin([8192, 81920])].groupby(["algo", "vocab"]).median(numeric_only=True)
rows = []
for k, h, dd, s in cols[:-1]:
    cells = [f"{s * m.loc[(a, 8192), k]:.{dd}f} $\\to$ {s * m.loc[(a, 81920), k]:.{dd}f}" for a in ("bpe", "unigram", "superbpe")]
    rows.append(f"{h} & " + " & ".join(cells) + " \\\\")
(OUT / "tab_exp3_all.tex").write_text("\\begin{tabular}{lccc}\n\\toprule\n & BPE & Unigram & SuperBPE \\\\\n\\midrule\n"
    + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n")
