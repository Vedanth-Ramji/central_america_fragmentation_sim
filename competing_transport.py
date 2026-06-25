import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# ============================================================
# Central American Fragmentation -> Gulf Stream Transport Model
# ============================================================
#     q/q0 = Q_F / (Q_F + alpha * Q_D)
#
#   q/q0   = remaining Gulf Stream strength relative to today
#   Q_F    = present Florida Current transport, Gulf Stream proxy
#   Q_D    = diverted transport capacity of the new seaway
#   alpha  = fraction of diverted transport that actually competes
#            with the northward route (the rest mixes/advects away)
# ============================================================

# Grounding values
Q_F = 32.0          # (10^6 m^3)/s, long-run Florida Current transport
MAX_COOLING = 10.0  # deg C cooling if Gulf Stream heat transport fully lost

# Effectiveness coefficient, calibrated to Klocker et al. (full GCM).
# At their open-seaway inflow (Q_D ~ 14 x10^6 m^3/s) northward heat
# transport falls 16-22%. Solving q/q0 = Q_F/(Q_F + alpha*Q_D) for alpha:
#   22% loss (q/q0 = 0.78) -> alpha ~ 0.65
# We adopt 0.65 as central
ALPHA = 0.65
ALPHA_DOWNSIDE = 0.44
Q_D_CALIB = 14.0    # Klocker open-seaway inflow used for calibration


# Model functions
def gulf_stream_strength(q_diverted, alpha=ALPHA):
    """Remaining Gulf Stream strength: q/q0 = Q_F / (Q_F + alpha * Q_D)."""
    return Q_F / (Q_F + alpha * q_diverted)


def implied_cooling(q_relative, max_cooling=MAX_COOLING):
    """Map strength loss to cooling. q_rel=1 -> 0 C; q_rel=0 -> -max_cooling."""
    return -max_cooling * (1 - q_relative)


# Calibration check: confirm the model reproduces Klocker at its inflow
q_calib = gulf_stream_strength(Q_D_CALIB, ALPHA)
print("Calibration check (Klocker, Q_D = %.0f, alpha = %.2f):" % (Q_D_CALIB, ALPHA))
print("  q/q0 = %.3f  ->  transport loss = %.1f%% (Klocker upper end ~22%%)"
      % (q_calib, 100 * (1 - q_calib)))


# Scenario setup
scenarios = {
    "Low published-scale diversion": {
        "Q_D": 14.1,
        "Description": "Sentman et al. wide/shallow seaway scale (~Klocker inflow)"
    },
    "High published-scale diversion": {
        "Q_D": 23.1,
        "Description": "Sentman et al. deep-seaway scale (scenario anchor)"
    },
    "Funnelled fragmentation": {
        "Q_D": 40.0,
        "Description": "Upside: remaining land funnels flow toward Pacific exits"
    },
    # Removed: throughflow saturates near the low-20s (10x depth change in
    # Sentman only raised inflow ~60%), so these inflow rates are not
    # physically deliverable. Re-add only with an explicit justification.
    # "Extreme island-chain breach": {"Q_D": 90.0, ...},
    # "Upper-bound stress case":     {"Q_D": 127.0, ...},
}

# Run scenario table
rows = []
for scenario_name, params in scenarios.items():
    q_d = params["Q_D"]
    q_rel = gulf_stream_strength(q_d)          # uses ALPHA
    cooling = implied_cooling(q_rel)
    rows.append({
        "Scenario": scenario_name,
        "Q_D (10^6 m^3)/s": q_d,
        "alpha": ALPHA,
        "Relative Gulf Stream strength": q_rel,
        "Transport loss": 1 - q_rel,
        "Implied cooling C": cooling,
        "Description": params["Description"]
    })

df = pd.DataFrame(rows)
print("\nScenario results (alpha = %.2f):" % ALPHA)
print(df.round(3))

# Presentation table
presentation = df.copy()
presentation["Remaining strength (%)"] = 100 * presentation["Relative Gulf Stream strength"]
presentation["Transport loss (%)"] = 100 * presentation["Transport loss"]
print("\nPresentation table:")
print(presentation[[
    "Scenario", "Q_D (10^6 m^3)/s", "alpha",
    "Remaining strength (%)", "Transport loss (%)", "Implied cooling C",
]].round(1))

# Plot: Gulf Stream strength (q/q0) vs diverted transport, with alpha band
# Plot: Gulf Stream strength (q/q0) vs diverted transport
q_d_grid = np.linspace(0, 50, 300)
q_central = np.array([gulf_stream_strength(q, ALPHA) for q in q_d_grid])

plt.figure(figsize=(8, 5))
plt.plot(q_d_grid, q_central, label=f"Modeled strength (alpha = {ALPHA:.2f})")

# Scenario points
for _, row in df.iterrows():
    plt.scatter(row["Q_D (10^6 m^3)/s"],
                row["Relative Gulf Stream strength"], zorder=5)
    plt.text(row["Q_D (10^6 m^3)/s"],
             row["Relative Gulf Stream strength"],
             f"  {row['Scenario']}", va="center", fontsize=8)

plt.axhline(1.0, color="black", linestyle="--", label="Present strength")
plt.axhline(0.5, color="orange", linestyle="--", label="50% remaining")

plt.xlabel("Diverted transport capacity, Q_D ((10^6 m^3)/s)")
plt.ylabel("Relative Gulf Stream strength, q/q0")
plt.title("Gulf Stream weakening from Central American transport diversion")
plt.legend()
plt.tight_layout()
plt.show()

# Plot: implied cooling vs diverted transport
cooling_central = np.array([implied_cooling(gulf_stream_strength(q, ALPHA))
                            for q in q_d_grid])

plt.figure(figsize=(8, 5))
plt.plot(q_d_grid, cooling_central, label=f"Illustrative cooling (alpha = {ALPHA:.2f})")

# Scenario points
for _, row in df.iterrows():
    plt.scatter(row["Q_D (10^6 m^3)/s"], row["Implied cooling C"], zorder=5)
    plt.text(row["Q_D (10^6 m^3)/s"], row["Implied cooling C"],
             f"  {row['Scenario']}", va="center", fontsize=8)

plt.axhline(0.0, color="black", linestyle="--", label="No cooling")

plt.xlabel("Diverted transport capacity, Q_D ((10^6 m^3)/s)")
plt.ylabel("Illustrative regional cooling, deg C")
plt.title("Illustrative cooling from reduced Gulf Stream heat transport")
plt.legend()
plt.tight_layout()
plt.show()

# Inverse: Q_D required for a target strength, given alpha
def q_diverted_for_target_strength(q_target, alpha=ALPHA):
    """Solve q_target = Q_F / (Q_F + alpha*Q_D) for Q_D."""
    return (Q_F / alpha) * (1.0 / q_target - 1.0)

targets = {"50% remaining": 0.50, "25% remaining": 0.25, "20% remaining": 0.20}
target_rows = [{
    "Target": name,
    "Target q/q0": q_t,
    "Required Q_D (10^6 m^3)/s": q_diverted_for_target_strength(q_t),
} for name, q_t in targets.items()]
print("\nDiverted transport required for target strength (alpha = %.2f):" % ALPHA)
print(pd.DataFrame(target_rows).round(1))
