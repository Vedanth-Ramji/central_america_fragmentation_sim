import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# ============================================================
# Central American Fragmentation -> Gulf Stream Transport Model
# ============================================================
# Core idea:
# A fragmented Central America creates a new Atlantic-Pacific outlet.
# This outlet competes with the existing Caribbean -> Florida Current
# -> Gulf Stream route.
#
# The model estimates:
#
#     q/q0 = Q_F / (Q_F + Q_D)
#
# where:
#   q/q0 = remaining Gulf Stream strength relative to today
#   Q_F  = present Florida Current transport, used as Gulf Stream proxy
#   Q_D  = effective diverted transport capacity of the new seaway
#
# Q_D is the only scenario variable. It directly captures how much
# transport capacity the new Atlantic-Pacific passage creates.
# ============================================================

# Grounding values
Q_F = 32.0
# (10^6 m^3)/s, approximate long-run Florida Current transport

MAX_COOLING = 10.0
# deg C cooling if Gulf Stream heat transport were fully lost.

# Model functions
def gulf_stream_strength(q_diverted):
    """
    Estimate remaining Gulf Stream strength using a transport-budget model.

    Parameters
    ----------
    q_diverted : float
        Effective diverted transport capacity of the new Atlantic-Pacific
        passage, in (10^6 m^3)/s.

    Returns
    -------
    q_relative : float
        Gulf Stream strength relative to today.
    """

    q_relative = Q_F / (Q_F + q_diverted)
    return q_relative

def implied_cooling(q_relative, max_cooling=MAX_COOLING):
    """
    Convert Gulf Stream heat-transport loss into illustrative cooling.

    If q_relative = 1, cooling = 0.
    If q_relative = 0, cooling = -max_cooling.
    """

    return -max_cooling * (1 - q_relative)

# Scenario setup
scenarios = {
    "Low published-scale diversion": {
        "Q_D": 14.1,
        "Description": "Sentman et al. wide/shallow seaway scale"
    },
    "High published-scale diversion": {
        "Q_D": 23.1,
        "Description": "Sentman et al. deep-seaway scale"
    },
    "Funnelled fragmentation": {
        "Q_D": 40.0,
        "Description": "Hypothetical remaining land funnels flow toward Pacific exits"
    },
    "Extreme island-chain breach": {
        "Q_D": 90.0,
        "Description": "Multiple large/deep gaps create much larger diversion"
    },
    "Upper-bound stress case": {
        "Q_D": 127.0,
        "Description": "Approximate diverted capacity needed for 80% transport loss"
    },
}

# Run scenario table
rows = []

for scenario_name, params in scenarios.items():

    q_d = params["Q_D"]

    q_rel = gulf_stream_strength(q_d)
    cooling = implied_cooling(q_rel)

    rows.append({
        "Scenario": scenario_name,
        "Q_D (10^6 m^3)/s": q_d,
        "Relative Gulf Stream strength": q_rel,
        "Transport loss": 1 - q_rel,
        "Implied cooling C": cooling,
        "Description": params["Description"]
    })

df = pd.DataFrame(rows)

print("\nScenario results:")
print(df.round(3))


# Cleaner presentation table
presentation = df.copy()

presentation["Remaining strength (%)"] = (
    100 * presentation["Relative Gulf Stream strength"]
)

presentation["Transport loss (%)"] = (
    100 * presentation["Transport loss"]
)

print("\nPresentation table:")
print(
    presentation[
        [
            "Scenario",
            "Q_D (10^6 m^3)/s",
            "Remaining strength (%)",
            "Transport loss (%)",
            "Implied cooling C",
        ]
    ].round(1)
)

# Plot: Gulf Stream strength vs diverted transport
q_d_grid = np.linspace(0, 140, 300)

q_values = np.array([
    gulf_stream_strength(q_d)
    for q_d in q_d_grid
])

plt.figure(figsize=(8, 5))

plt.plot(
    q_d_grid,
    q_values,
    label="Modeled Gulf Stream strength"
)

# Add scenario points
for _, row in df.iterrows():
    plt.scatter(
        row["Q_D (10^6 m^3)/s"],
        row["Relative Gulf Stream strength"]
    )
    plt.text(
        row["Q_D (10^6 m^3)/s"],
        row["Relative Gulf Stream strength"],
        f"  {row['Scenario']}",
        va="center",
        fontsize=8
    )

plt.axhline(
    1.0,
    color="black",
    linestyle="--",
    label="Present strength"
)

plt.axhline(
    0.5,
    color="orange",
    linestyle="--",
    label="50% remaining"
)

plt.axhline(
    0.2,
    color="red",
    linestyle="--",
    label="20% remaining"
)

plt.xlabel("Effective diverted transport capacity, Q_D ((10^6 m^3)/s)")
plt.ylabel("Relative Gulf Stream strength, q/q0")
plt.title("Gulf Stream weakening from Central American transport diversion")
plt.legend()
plt.tight_layout()
plt.show()

# Plot: implied cooling vs diverted transport
cooling_values = np.array([
    implied_cooling(q)
    for q in q_values
])

plt.figure(figsize=(8, 5))

plt.plot(
    q_d_grid,
    cooling_values,
    label="Illustrative regional cooling"
)

# Add scenario points
for _, row in df.iterrows():
    plt.scatter(
        row["Q_D (10^6 m^3)/s"],
        row["Implied cooling C"]
    )
    plt.text(
        row["Q_D (10^6 m^3)/s"],
        row["Implied cooling C"],
        f"  {row['Scenario']}",
        va="center",
        fontsize=8
    )

plt.axhline(
    0.0,
    color="black",
    linestyle="--",
    label="No cooling"
)

plt.axhline(
    -5.0,
    color="orange",
    linestyle="--",
    label="-5 C"
)

plt.axhline(
    -8.0,
    color="red",
    linestyle="--",
    label="-8 C"
)

plt.xlabel("Effective diverted transport capacity, Q_D ((10^6 m^3)/s)")
plt.ylabel("Illustrative regional cooling, deg C")
plt.title("Illustrative cooling from reduced Gulf Stream heat transport")
plt.legend()
plt.tight_layout()
plt.show()

# Check: Q_D required for target Gulf Stream strength
def q_diverted_for_target_strength(q_target):
    """
    Solve q_target = Q_F / (Q_F + Q_D) for Q_D.

    Parameters
    ----------
    q_target : float
        Target relative Gulf Stream strength, q/q0.

    Returns
    -------
    q_diverted_required : float
        Required diverted transport capacity, in (10^6 m^3)/s.
    """

    return Q_F * (1 / q_target - 1)


targets = {
    "50% remaining": 0.50,
    "25% remaining": 0.25,
    "20% remaining": 0.20,
}

target_rows = []

for target_name, q_target in targets.items():
    q_d_required = q_diverted_for_target_strength(q_target)

    target_rows.append({
        "Target": target_name,
        "Target q/q0": q_target,
        "Required Q_D (10^6 m^3)/s": q_d_required
    })

target_df = pd.DataFrame(target_rows)

print("\nDiverted transport required for target Gulf Stream strength:")
print(target_df.round(1))
