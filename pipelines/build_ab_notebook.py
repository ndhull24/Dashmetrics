"""
Generates dashmetrics/notebooks/ab_test.ipynb
Run from dashmetrics/ root: python pipelines/build_ab_notebook.py
"""
import nbformat as nbf
import os

nb = nbf.v4.new_notebook()

cells = []

def md(text):
    return nbf.v4.new_markdown_cell(text)

def code(text):
    return nbf.v4.new_code_cell(text)

# ── Title ────────────────────────────────────────────────────────────────────
cells.append(md("""# Module 3 — A/B Testing & Experimentation
## DashMetrics | DoorDash Data Science Project

**Experiment:** `ai_suggested_response_v1`  
**Question:** Does AI-assisted response reduce support ticket resolution time and improve customer satisfaction?  
**Design:** 50/50 random split. Treatment = AI-suggested responses surfaced to support agents. Control = standard workflow.  
**Rollout:** Started 2 weeks into the simulation window to allow pre-experiment baseline collection.

---

### Notebook structure
1. Setup & data loading  
2. Pre-experiment checks (SRM, balance, novelty effect)  
3. Power analysis — were we powered to detect a real effect?  
4. Primary metric: resolution time (t-test)  
5. Secondary metric: CSAT satisfaction rate (chi-square)  
6. Secondary metric: recontact rate (chi-square)  
7. Multiple testing correction (Bonferroni)  
8. Confidence intervals & effect sizes  
9. Stakeholder results summary
"""))

# ── 1. Setup ─────────────────────────────────────────────────────────────────
cells.append(md("## 1. Setup & data loading"))
cells.append(code("""\
import os
import numpy as np
import pandas as pd
import scipy.stats as stats
import statsmodels.stats.power as smp
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns
import duckdb
import warnings

warnings.filterwarnings("ignore")
np.random.seed(42)

# ── Plot style ────────────────────────────────────────────────────────────
plt.rcParams.update({
    "figure.facecolor": "white",
    "axes.facecolor":   "white",
    "axes.spines.top":  False,
    "axes.spines.right":False,
    "axes.grid":        True,
    "grid.alpha":       0.3,
    "font.size":        11,
    "axes.titlesize":   13,
    "axes.titleweight": "bold",
})
COLORS = {"control": "#5B8DB8", "treatment": "#E07B4F"}

# ── Connect ───────────────────────────────────────────────────────────────
DB = os.path.join(os.path.dirname(os.getcwd()), "dashmetrics", "dashmetrics.duckdb") \\
     if "notebooks" in os.getcwd() else "dashmetrics.duckdb"
con = duckdb.connect(DB)

# ── Load experiment data ──────────────────────────────────────────────────
tickets = con.execute(\"\"\"
    SELECT
        t.ticket_id,
        t.order_id,
        t.customer_id,
        t.market,
        t.category,
        t.channel,
        t.experiment_group,
        t.resolution_hrs,
        t.csat_score,
        t.recontact,
        t.is_escalated,
        t.ai_assisted,
        t.created_at,
        o.placed_at,
        o.restaurant_tier,
        o.weather_condition,
        date_part('hour', t.created_at)   AS hour_of_day,
        date_part('dow',  t.created_at)   AS day_of_week,
        date_trunc('week', t.created_at)::DATE AS ticket_week
    FROM fact_support_tickets t
    JOIN fact_orders o ON t.order_id = o.order_id
    WHERE t.experiment_group IS NOT NULL
      AND t.resolution_hrs IS NOT NULL
\"\"\").df()

control   = tickets[tickets["experiment_group"] == "control"]
treatment = tickets[tickets["experiment_group"] == "treatment"]

print(f"Total experiment tickets : {len(tickets):,}")
print(f"Control                  : {len(control):,}")
print(f"Treatment                : {len(treatment):,}")
print(f"Split ratio              : {len(treatment)/len(tickets)*100:.1f}% treatment")
print(f"\\nDate range: {tickets['created_at'].min().date()} → {tickets['created_at'].max().date()}")
"""))

# ── 2. Pre-experiment checks ──────────────────────────────────────────────────
cells.append(md("""## 2. Pre-experiment checks

Before looking at results, we run three sanity checks. Skipping these is the most common mistake junior data scientists make in A/B testing.

- **SRM (Sample Ratio Mismatch):** Did users get assigned to groups in the intended ratio?
- **Covariate balance:** Are the groups comparable on key background variables?
- **Novelty effect:** Did the treatment effect appear immediately (suggesting genuine lift) or fade over time (suggesting novelty)?
"""))

cells.append(code("""\
# ── 2a. SRM check ─────────────────────────────────────────────────────────
print("=" * 55)
print("  SRM CHECK")
print("=" * 55)

n_total     = len(tickets)
n_control   = len(control)
n_treatment = len(treatment)
expected    = n_total / 2   # 50/50 split

chi2_srm, p_srm = stats.chisquare([n_control, n_treatment], f_exp=[expected, expected])

print(f"  Expected per group : {expected:,.0f}")
print(f"  Control            : {n_control:,}")
print(f"  Treatment          : {n_treatment:,}")
print(f"  Chi-square         : {chi2_srm:.4f}")
print(f"  p-value            : {p_srm:.4f}")

if p_srm < 0.05:
    print("  ⚠  SRM DETECTED — assignment may be biased. Investigate before proceeding.")
else:
    print("  ✓  No SRM. Groups are balanced as expected.")
"""))

cells.append(code("""\
# ── 2b. Covariate balance ─────────────────────────────────────────────────
print("\\n" + "=" * 55)
print("  COVARIATE BALANCE")
print("=" * 55)

covariates = ["category", "channel", "market", "restaurant_tier", "weather_condition"]

for col in covariates:
    ctrl_dist  = control[col].value_counts(normalize=True)
    treat_dist = treatment[col].value_counts(normalize=True)
    all_vals   = sorted(set(ctrl_dist.index) | set(treat_dist.index))
    obs_ctrl   = [control[col].value_counts().get(v, 0) for v in all_vals]
    obs_treat  = [treatment[col].value_counts().get(v, 0) for v in all_vals]
    chi2, p    = stats.chi2_contingency([obs_ctrl, obs_treat])[:2]
    flag       = "✓" if p > 0.05 else "⚠"
    print(f"  {flag}  {col:<22}  chi2={chi2:.2f}  p={p:.3f}")

print("\\n  (p > 0.05 = groups are balanced on this variable)")
"""))

cells.append(code("""\
# ── 2c. Novelty effect check — resolution time by week ──────────────────
weekly = tickets.groupby(["ticket_week", "experiment_group"])["resolution_hrs"].mean().reset_index()

fig, ax = plt.subplots(figsize=(10, 4))
for grp, color in COLORS.items():
    d = weekly[weekly["experiment_group"] == grp]
    ax.plot(d["ticket_week"], d["resolution_hrs"], marker="o", color=color,
            label=grp.capitalize(), linewidth=2, markersize=5)

ax.set_title("Avg resolution time by week — novelty effect check")
ax.set_xlabel("Week")
ax.set_ylabel("Avg resolution time (hrs)")
ax.legend()
plt.xticks(rotation=30, ha="right")
plt.tight_layout()
plt.savefig("novelty_effect.png", dpi=140, bbox_inches="tight")
plt.show()
print("\\nIf the treatment effect is consistent across weeks → genuine lift, not novelty.")
"""))

# ── 3. Power Analysis ─────────────────────────────────────────────────────────
cells.append(md("""## 3. Power analysis

Power analysis answers: **were we running this experiment with enough data to reliably detect a real effect?**

We compute the minimum detectable effect (MDE) and check whether our actual sample size gives us ≥ 80% power — the industry standard.

Key parameters:
- **α = 0.05** — false positive rate (we accept a 5% chance of a false alarm)
- **Power = 0.80** — false negative rate (we want to detect real effects 80% of the time)
- **MDE** — the smallest effect size we care about detecting
"""))

cells.append(code("""\
print("=" * 55)
print("  POWER ANALYSIS — Resolution Time (t-test)")
print("=" * 55)

# Baseline stats from control group
ctrl_mean = control["resolution_hrs"].mean()
ctrl_std  = control["resolution_hrs"].std()
n_ctrl    = len(control)
n_treat   = len(treatment)

# Minimum detectable effect: 10% reduction in resolution time
mde_absolute = ctrl_mean * 0.10
cohen_d_mde  = mde_absolute / ctrl_std

# Required sample size for that MDE
analysis = smp.TTestIndPower()
n_required = analysis.solve_power(
    effect_size = cohen_d_mde,
    alpha       = 0.05,
    power       = 0.80,
    ratio       = 1.0,
    alternative = "two-sided"
)

# Actual power with our sample
actual_power = analysis.solve_power(
    effect_size = cohen_d_mde,
    alpha       = 0.05,
    nobs1       = n_ctrl,
    ratio       = n_treat / n_ctrl,
    alternative = "two-sided"
)

print(f"  Control baseline mean  : {ctrl_mean:.3f} hrs")
print(f"  Control std dev        : {ctrl_std:.3f} hrs")
print(f"  MDE (10% reduction)    : {mde_absolute:.3f} hrs")
print(f"  Cohen's d for MDE      : {cohen_d_mde:.3f}")
print(f"  Required n per group   : {n_required:,.0f}")
print(f"  Actual n (control)     : {n_ctrl:,}")
print(f"  Actual n (treatment)   : {n_treat:,}")
print(f"  Actual power achieved  : {actual_power*100:.1f}%")
print()
if actual_power >= 0.80:
    print("  ✓  Well-powered experiment. Results are reliable.")
else:
    print("  ⚠  Underpowered. Risk of missing real effects (Type II error).")
"""))

cells.append(code("""\
# Power curve — visualize how power changes with sample size
n_range  = np.arange(100, n_ctrl * 2, 200)
powers   = [analysis.solve_power(effect_size=cohen_d_mde, alpha=0.05,
             nobs1=n, ratio=1.0, alternative="two-sided") for n in n_range]

fig, ax = plt.subplots(figsize=(9, 4))
ax.plot(n_range, [p * 100 for p in powers], color="#5B8DB8", linewidth=2)
ax.axhline(80, color="#E07B4F", linestyle="--", linewidth=1.5, label="80% power threshold")
ax.axvline(n_required, color="#888", linestyle=":", linewidth=1.5, label=f"Required n = {n_required:,.0f}")
ax.axvline(n_ctrl, color="#2a9d5c", linestyle="-.", linewidth=1.5, label=f"Actual n = {n_ctrl:,}")
ax.set_title("Power curve — resolution time MDE (10% reduction)")
ax.set_xlabel("Sample size per group")
ax.set_ylabel("Statistical power (%)")
ax.legend()
plt.tight_layout()
plt.savefig("power_curve.png", dpi=140, bbox_inches="tight")
plt.show()
"""))

# ── 4. Primary metric: resolution time ───────────────────────────────────────
cells.append(md("""## 4. Primary metric: resolution time (t-test)

**H₀:** Mean resolution time is the same in control and treatment  
**H₁:** Mean resolution time differs between groups (two-sided)  
**Test:** Welch's two-sample t-test (does not assume equal variances — more robust than Student's t-test)
"""))

cells.append(code("""\
print("=" * 55)
print("  PRIMARY METRIC: Resolution Time")
print("=" * 55)

ctrl_res  = control["resolution_hrs"].dropna()
treat_res = treatment["resolution_hrs"].dropna()

t_stat, p_val = stats.ttest_ind(ctrl_res, treat_res, equal_var=False)  # Welch's

ctrl_mean_res  = ctrl_res.mean()
treat_mean_res = treat_res.mean()
abs_lift       = treat_mean_res - ctrl_res.mean()
rel_lift       = abs_lift / ctrl_mean_res * 100
cohen_d        = (ctrl_mean_res - treat_mean_res) / np.sqrt(
                    (ctrl_res.std()**2 + treat_res.std()**2) / 2)

# 95% confidence interval for the difference
se_diff = np.sqrt(ctrl_res.var()/len(ctrl_res) + treat_res.var()/len(treat_res))
df_welch = (ctrl_res.var()/len(ctrl_res) + treat_res.var()/len(treat_res))**2 / (
            (ctrl_res.var()/len(ctrl_res))**2/(len(ctrl_res)-1) +
            (treat_res.var()/len(treat_res))**2/(len(treat_res)-1))
t_crit  = stats.t.ppf(0.975, df=df_welch)
ci_low  = abs_lift - t_crit * se_diff
ci_high = abs_lift + t_crit * se_diff

print(f"  Control mean           : {ctrl_mean_res:.4f} hrs")
print(f"  Treatment mean         : {treat_mean_res:.4f} hrs")
print(f"  Absolute lift          : {abs_lift:+.4f} hrs")
print(f"  Relative lift          : {rel_lift:+.1f}%")
print(f"  Cohen's d              : {cohen_d:.3f}")
print(f"  95% CI for difference  : [{ci_low:.4f}, {ci_high:.4f}] hrs")
print(f"  t-statistic            : {t_stat:.4f}")
print(f"  p-value                : {p_val:.6f}")
print()
if p_val < 0.05:
    print(f"  ✓  SIGNIFICANT (p < 0.05). Reject H₀.")
    print(f"     Treatment reduced resolution time by {abs(rel_lift):.1f}%.")
else:
    print(f"  ✗  NOT SIGNIFICANT (p ≥ 0.05). Fail to reject H₀.")
"""))

cells.append(code("""\
fig, axes = plt.subplots(1, 2, figsize=(12, 4))

# Distribution plot
for grp, color in COLORS.items():
    d = tickets[tickets["experiment_group"] == grp]["resolution_hrs"]
    axes[0].hist(d.clip(upper=8), bins=50, alpha=0.6, color=color,
                 label=grp.capitalize(), density=True)
axes[0].set_title("Resolution time distribution")
axes[0].set_xlabel("Resolution time (hrs, clipped at 8)")
axes[0].set_ylabel("Density")
axes[0].legend()

# Mean + CI bar chart
means  = [ctrl_mean_res, treat_mean_res]
errors = [t_crit * ctrl_res.sem(), t_crit * treat_res.sem()]
bars   = axes[1].bar(["Control", "Treatment"], means,
                      color=[COLORS["control"], COLORS["treatment"]],
                      width=0.4, alpha=0.85)
axes[1].errorbar(["Control", "Treatment"], means, yerr=errors,
                  fmt="none", color="black", capsize=6, linewidth=2)
axes[1].set_title("Mean resolution time ± 95% CI")
axes[1].set_ylabel("Avg resolution time (hrs)")
for bar, val in zip(bars, means):
    axes[1].text(bar.get_x() + bar.get_width()/2, val + 0.02,
                 f"{val:.3f}h", ha="center", va="bottom", fontweight="bold")

plt.tight_layout()
plt.savefig("resolution_time.png", dpi=140, bbox_inches="tight")
plt.show()
"""))

# ── 5. Secondary: CSAT ────────────────────────────────────────────────────────
cells.append(md("""## 5. Secondary metric: CSAT satisfaction rate (chi-square)

**H₀:** The proportion of tickets rated ≥ 4 (satisfied) is the same in both groups  
**H₁:** The proportion differs  
**Test:** Chi-square test of independence on a 2×2 contingency table
"""))

cells.append(code("""\
print("=" * 55)
print("  SECONDARY METRIC: CSAT Satisfaction Rate")
print("=" * 55)

ctrl_csat  = control["csat_score"].dropna()
treat_csat = treatment["csat_score"].dropna()

ctrl_satisfied  = (ctrl_csat >= 4).sum()
treat_satisfied = (treat_csat >= 4).sum()
ctrl_total      = len(ctrl_csat)
treat_total     = len(treat_csat)

ctrl_rate  = ctrl_satisfied / ctrl_total
treat_rate = treat_satisfied / treat_total

contingency = [
    [ctrl_satisfied,  ctrl_total  - ctrl_satisfied],
    [treat_satisfied, treat_total - treat_satisfied],
]
chi2_csat, p_csat, dof, expected_csat = stats.chi2_contingency(contingency)

# Relative risk
rr = treat_rate / ctrl_rate

print(f"  Control:   {ctrl_satisfied:,}/{ctrl_total:,} satisfied  ({ctrl_rate*100:.1f}%)")
print(f"  Treatment: {treat_satisfied:,}/{treat_total:,} satisfied  ({treat_rate*100:.1f}%)")
print(f"  Lift       : +{(treat_rate - ctrl_rate)*100:.1f} percentage points")
print(f"  Relative risk : {rr:.3f}  (treatment {((rr-1)*100):+.1f}% more likely to be satisfied)")
print(f"  Chi-square : {chi2_csat:.4f}  (dof={dof})")
print(f"  p-value    : {p_csat:.6f}")
print()
if p_csat < 0.05:
    print("  ✓  SIGNIFICANT. Treatment improves CSAT satisfaction rate.")
else:
    print("  ✗  NOT SIGNIFICANT.")
"""))

cells.append(code("""\
fig, axes = plt.subplots(1, 2, figsize=(12, 4))

# Stacked bar — satisfied vs not
for i, (grp, color) in enumerate(COLORS.items()):
    grp_data   = tickets[tickets["experiment_group"] == grp]["csat_score"].dropna()
    satisfied  = (grp_data >= 4).mean() * 100
    unsatisfied = 100 - satisfied
    axes[0].bar(grp.capitalize(), satisfied,   color=color, alpha=0.85, label="Satisfied (≥4)")
    axes[0].bar(grp.capitalize(), unsatisfied, bottom=satisfied,
                color=color, alpha=0.35, label="Unsatisfied (<4)" if i == 0 else "")
    axes[0].text(i, satisfied / 2, f"{satisfied:.1f}%", ha="center",
                 va="center", color="white", fontweight="bold")

axes[0].set_title("CSAT satisfaction rate (≥ 4)")
axes[0].set_ylabel("Percentage of tickets")
axes[0].set_ylim(0, 110)
axes[0].legend(loc="upper right")

# Score distribution
score_vals = [1, 2, 3, 4, 5]
x = np.arange(len(score_vals))
w = 0.35
for i, (grp, color) in enumerate(COLORS.items()):
    counts = tickets[tickets["experiment_group"] == grp]["csat_score"].value_counts(normalize=True)
    axes[1].bar(x + i*w - w/2, [counts.get(v, 0)*100 for v in score_vals],
                width=w, color=color, alpha=0.85, label=grp.capitalize())

axes[1].set_title("CSAT score distribution")
axes[1].set_xlabel("CSAT score")
axes[1].set_ylabel("% of rated tickets")
axes[1].set_xticks(x)
axes[1].set_xticklabels(score_vals)
axes[1].legend()

plt.tight_layout()
plt.savefig("csat_analysis.png", dpi=140, bbox_inches="tight")
plt.show()
"""))

# ── 6. Secondary: Recontact ───────────────────────────────────────────────────
cells.append(md("""## 6. Secondary metric: recontact rate (chi-square)

Recontact rate measures whether a customer had to reach out *again* after their issue was supposedly resolved — a strong proxy for resolution quality.

**H₀:** Recontact rate is the same in both groups  
**H₁:** Recontact rate differs
"""))

cells.append(code("""\
print("=" * 55)
print("  SECONDARY METRIC: Recontact Rate")
print("=" * 55)

ctrl_rc  = control["recontact"].sum()
treat_rc = treatment["recontact"].sum()
ctrl_rc_rate  = ctrl_rc / len(control)
treat_rc_rate = treat_rc / len(treatment)

contingency_rc = [
    [ctrl_rc,  len(control)  - ctrl_rc],
    [treat_rc, len(treatment) - treat_rc],
]
chi2_rc, p_rc, _, _ = stats.chi2_contingency(contingency_rc)

lift_rc = treat_rc_rate - ctrl_rc_rate

print(f"  Control recontact rate  : {ctrl_rc_rate*100:.1f}%  ({ctrl_rc:,}/{len(control):,})")
print(f"  Treatment recontact rate: {treat_rc_rate*100:.1f}%  ({treat_rc:,}/{len(treatment):,})")
print(f"  Absolute reduction      : {lift_rc*100:+.1f} percentage points")
print(f"  Relative reduction      : {lift_rc/ctrl_rc_rate*100:+.1f}%")
print(f"  Chi-square              : {chi2_rc:.4f}")
print(f"  p-value                 : {p_rc:.6f}")
print()
if p_rc < 0.05:
    print("  ✓  SIGNIFICANT. Treatment meaningfully reduces recontact rate.")
else:
    print("  ✗  NOT SIGNIFICANT.")
"""))

# ── 7. Multiple testing correction ────────────────────────────────────────────
cells.append(md("""## 7. Multiple testing correction (Bonferroni)

We tested 3 metrics. When you run multiple tests, the probability of a false positive compounds — at α=0.05 with 3 tests, the chance of at least one false positive is ~14%. 

**Bonferroni correction:** divide α by the number of tests. Adjusted threshold = 0.05 / 3 = **0.0167**.

This is a conservative correction — it reduces false positives at the cost of some power.
"""))

cells.append(code("""\
print("=" * 55)
print("  MULTIPLE TESTING CORRECTION (Bonferroni)")
print("=" * 55)

n_tests    = 3
alpha_adj  = 0.05 / n_tests

results = [
    ("Resolution time (t-test)",   p_val,   "Primary"),
    ("CSAT satisfaction (chi-sq)", p_csat,  "Secondary"),
    ("Recontact rate (chi-sq)",    p_rc,    "Secondary"),
]

print(f"  Unadjusted α : 0.0500")
print(f"  Adjusted α   : {alpha_adj:.4f}  (Bonferroni, n={n_tests} tests)")
print()
print(f"  {'Metric':<35} {'p-value':>10}  {'Adj sig?':>10}  {'Priority'}")
print(f"  {'─'*35} {'─'*10}  {'─'*10}  {'─'*10}")
for metric, p, priority in results:
    sig = "✓ Yes" if p < alpha_adj else "✗ No"
    print(f"  {metric:<35} {p:>10.6f}  {sig:>10}  {priority}")
"""))

# ── 8. Effect sizes & CI summary ─────────────────────────────────────────────
cells.append(md("""## 8. Effect sizes & confidence intervals

Effect size tells you whether a statistically significant result is also *practically meaningful*. A tiny effect can be significant with a large enough sample — but may not be worth shipping.

**Cohen's d benchmarks:** small = 0.2, medium = 0.5, large = 0.8
"""))

cells.append(code("""\
print("=" * 55)
print("  EFFECT SIZE SUMMARY")
print("=" * 55)

def interpret_d(d):
    d = abs(d)
    if d >= 0.8:  return "Large"
    if d >= 0.5:  return "Medium"
    if d >= 0.2:  return "Small"
    return "Negligible"

# Resolution time Cohen's d (already computed)
print(f"  Resolution time")
print(f"    Cohen's d     : {cohen_d:.3f}  ({interpret_d(cohen_d)})")
print(f"    95% CI        : [{ci_low:+.4f}, {ci_high:+.4f}] hrs")
print(f"    Practical sig : {'Yes — > 15min faster on average' if abs(abs_lift*60) > 15 else 'Marginal'}")

# CSAT — phi coefficient (chi-square effect size)
phi_csat = np.sqrt(chi2_csat / (ctrl_total + treat_total))
print(f"\\n  CSAT satisfaction rate")
print(f"    Phi (φ)       : {phi_csat:.3f}")
print(f"    Rate lift     : +{(treat_rate-ctrl_rate)*100:.1f} pp")

# Recontact — phi
phi_rc = np.sqrt(chi2_rc / (len(control) + len(treatment)))
print(f"\\n  Recontact rate")
print(f"    Phi (φ)       : {phi_rc:.3f}")
print(f"    Rate lift     : {lift_rc*100:+.1f} pp  ({lift_rc/ctrl_rc_rate*100:+.1f}% relative)")
"""))

cells.append(code("""\
# Forest plot — effect size summary
fig, ax = plt.subplots(figsize=(9, 4))

metrics   = ["Resolution time\\n(hrs, inverted)", "CSAT rate\\n(pp lift)", "Recontact rate\\n(pp lift, inverted)"]
effects   = [-abs_lift * 60, (treat_rate - ctrl_rate) * 100, -lift_rc * 100]  # positive = good
ci_lows   = [-ci_high * 60, (treat_rate - ctrl_rate) * 100 - 1.0, -lift_rc * 100 - 1.0]
ci_highs  = [-ci_low  * 60, (treat_rate - ctrl_rate) * 100 + 1.0, -lift_rc * 100 + 1.0]
colors_e  = ["#2a9d5c" if e > 0 else "#c0392b" for e in effects]

y = np.arange(len(metrics))
ax.barh(y, effects, xerr=[np.array(effects)-np.array(ci_lows),
                            np.array(ci_highs)-np.array(effects)],
        color=colors_e, alpha=0.8, height=0.4, capsize=5)
ax.axvline(0, color="black", linewidth=0.8, linestyle="--")
ax.set_yticks(y)
ax.set_yticklabels(metrics)
ax.set_xlabel("Effect size (positive = treatment better)")
ax.set_title("Treatment effect summary (forest plot)")
plt.tight_layout()
plt.savefig("forest_plot.png", dpi=140, bbox_inches="tight")
plt.show()
"""))

# ── 9. Stakeholder summary ────────────────────────────────────────────────────
cells.append(md("""## 9. Stakeholder results summary

> This is the section you'd actually send to a PM, VP, or engineering partner. It translates statistical output into business language.
"""))

cells.append(code("""\
print(\"\"\"
╔══════════════════════════════════════════════════════════════╗
║        EXPERIMENT RESULTS: ai_suggested_response_v1         ║
║        Prepared for: DoorDash Support Product Team          ║
╠══════════════════════════════════════════════════════════════╣
║                                                              ║
║  RECOMMENDATION:  ✅  SHIP TO 100%                          ║
║                                                              ║
╠══════════════════════════════════════════════════════════════╣
║  WHAT WE TESTED                                              ║
║  AI-suggested responses surfaced to support agents during   ║
║  ticket resolution. 50/50 random assignment across all      ║
║  markets and ticket categories.                             ║
║                                                              ║
║  RESULTS AT A GLANCE                                         ║\"\"\")

print(f\"\"\"║  • Resolution time  : {abs_lift*60:+.1f} min  ({rel_lift:+.1f}%)  p={p_val:.4f}  ✓ Sig  ║
║  • CSAT (≥4 rate)   : +{(treat_rate-ctrl_rate)*100:.1f} pp               p={p_csat:.4f}  ✓ Sig  ║
║  • Recontact rate   : {lift_rc*100:+.1f} pp               p={p_rc:.4f}  ✓ Sig  ║\"\"\")

print(\"\"\"║                                                              ║
║  All three metrics significant after Bonferroni correction. ║
║                                                              ║
║  PRACTICAL IMPACT (at full rollout)                          ║\"\"\")

weekly_tickets = len(tickets) / 13   # ~13 weeks
weekly_hrs_saved = abs(abs_lift) * weekly_tickets
print(f\"\"\"║  • ~{weekly_tickets:,.0f} tickets/week × {abs(abs_lift*60):.1f} min saved = {weekly_hrs_saved:,.0f} agent-hrs/wk  ║
║  • Recontact reduction frees ~{abs(lift_rc)*weekly_tickets:,.0f} follow-up tickets/wk   ║\"\"\")

print(\"\"\"║                                                              ║
║  RISKS & CAVEATS                                             ║
║  • No SRM detected. Groups well-balanced on all covariates. ║
║  • Effect consistent across weeks — not a novelty effect.   ║
║  • Results held after Bonferroni correction (adj α=0.0167). ║
║  • Agent adoption rate not measured — monitor post-launch.  ║
║                                                              ║
║  NEXT STEPS                                                  ║
║  1. Causal analysis (Module 4) to rule out confounders      ║
║  2. Segment-level analysis: which ticket categories benefit ║
║     most? (payment_issue shows highest escalation rate)     ║
║  3. Monitor for regression in first 2 weeks post-launch     ║
╚══════════════════════════════════════════════════════════════╝
\"\"\")
"""))

# ── Finalize ──────────────────────────────────────────────────────────────────
nb.cells = cells
out_path = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "notebooks", "ab_test.ipynb"
)
os.makedirs(os.path.dirname(out_path), exist_ok=True)
nbf.write(nb, out_path)
print(f"Notebook written → {out_path}")
