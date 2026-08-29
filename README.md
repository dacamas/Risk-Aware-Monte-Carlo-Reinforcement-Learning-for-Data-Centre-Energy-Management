# Risk-Aware Monte Carlo Reinforcement Learning for Cost- and Carbon-Aware Data Centre Energy Management

> **This is a simulation study.** Every signal in this project — workload, electricity prices, grid
> carbon intensity, solar output, weather — is generated programmatically. No real data centre,
> electricity market or power grid was measured. The results describe behaviour inside this
> simulator and are **not** evidence of real-world energy or carbon savings.

A from-scratch tabular reinforcement-learning study. First-visit Monte Carlo control is trained on
a stochastic data-centre simulator and benchmarked against SARSA, Q-learning, three heuristic
controllers and a relaxed linear program, on cost, carbon, service level and thermal safety.

The research question is whether Monte Carlo control can learn a useful energy-management policy
in an episodic, stochastic environment — not whether it beats everything else. It partly does, and
the result is mixed in a way worth reading carefully.

---

## Headline results

Full experimental run: **40,000 training episodes per algorithm, evaluated on 800 held-out
simulated days** that were never used for training or hyperparameter selection.

| Policy | Cost ($/day) | Carbon (kgCO₂e/day) | SLA breach (unit-steps) | SLA rate | Peak (kW) | PUE | Renew. util. | Reward |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Static | 475.24 | 1242.82 | 101.3 | 0.009 | 315.3 | 1.329 | 0.834 | −76.63 |
| Greedy-Cost | 293.36 | 701.40 | 53.7 | 0.104 | 295.6 | 1.366 | 0.739 | −45.89 |
| **Rule-Based** | **235.30** | 823.71 | **6.5** | **0.001** | 386.7 | 1.364 | 0.750 | **−45.56** |
| **Monte Carlo** | 253.15 | **700.37** | 111.6 | 0.069 | 437.1 | 1.359 | **0.825** | −46.39 |
| SARSA | 284.90 | 720.81 | 165.8 | 0.086 | 434.6 | 1.359 | 0.814 | −49.60 |
| Q-Learning | 294.29 | 731.93 | 175.5 | 0.097 | 424.5 | 1.359 | 0.807 | −50.56 |

**What this says.**

- **Monte Carlo is clearly the strongest of the three RL methods.** Paired over identical test
  days it beats SARSA by +3.20 reward (p ≈ 1e-62, d = 0.65) and Q-learning by +4.16 (p ≈ 1e-81,
  d = 0.76). In this environment the unbiased full-episode return outperforms both bootstrapped
  TD targets.
- **It learns genuine carbon-awareness that the hand-written controller does not have.** Against
  the tuned rule-based baseline it cuts carbon by **15.0%** (−123.3 kg/day, d = −1.42) and lifts
  renewable utilisation from 0.750 to 0.825.
- **It does not win overall.** It pays for that carbon reduction with 7.6% higher cost and a much
  worse service level (SLA rate 0.069 vs 0.001), leaving it 0.83 reward behind the rule-based
  controller — statistically significant (p = 0.00026) but a small effect (d = −0.13).
- **Against an unmanaged facility the gap is large:** 46.7% lower cost and 43.6% lower carbon than
  static over-provisioning.

One caveat that belongs next to the table: the rule-based controller acts on the **continuous**
observation, while the RL agents see only the discretised state. Part of the remaining gap is
state aliasing, not algorithmic weakness.

---

## What's in the repository

| File | Description |
|---|---|
| `monte_carlo_data_center_energy_optimization.ipynb` | The complete project, with all outputs and 15 figures embedded |
| `requirements.txt` | Dependencies |
| `README.md` | This file |

The notebook is self-contained: no datasets, API keys or manual downloads. It runs top to bottom
in Google Colab and installs anything missing.

- `QUICK_RUN = True` — full pipeline at reduced budgets (12,000 episodes, 300 test days),
  roughly 10–15 minutes.
- `QUICK_RUN = False` — the configuration used for the committed run above (40,000 episodes,
  800 test days). Each algorithm trains in about four minutes; the whole notebook takes
  considerably longer.

Every table, figure and the closing research summary are regenerated from the actual run. No
result is hard-coded.

---

## The simulator

One episode is **one simulated day**: 96 timesteps of 15 minutes. A day is a deterministic
function of a single integer seed, which is what makes the one-step-lookahead baseline and the LP
benchmark solvable on exactly the day the agent faced.

- **Workload** — latency-sensitive demand (diurnal cycle, weekday/weekend shift, persistent AR(1)
  noise, multiplicative spikes) that must be served immediately, plus **flexible** work that
  arrives in lumps and carries a hard deadline. Work still queued at its deadline is dropped and
  counted as an SLA breach.
- **Electricity price** — time-of-use blocks with smoothed transitions, lognormal noise and
  occasional 2–4.5× spikes.
- **Grid carbon intensity** — *synthetic*, derived from a time-varying generation mix (nuclear,
  hydro, wind, grid solar, coal, gas) weighted by per-source life-cycle emission factors. Emissions
  are `grid_energy × carbon_intensity`, kept strictly separate from energy consumption throughout:
  a policy can cut emissions by consuming *less* or by consuming at *cleaner times*, and those are
  different levers.
- **On-site solar** — clear-sky diurnal profile with seasonal amplitude and a persistent
  cloud-cover process; one day in five is heavily overcast.
- **Battery** — charge/discharge efficiencies, power ratings, hard SOC bounds, degradation cost.
- **Servers** — idle plus load-proportional power, slew-limited fleet re-provisioning.
- **Thermal** — lumped-capacitance hall with a proportional cooling controller whose **COP and
  capacity both derate as outdoor temperature rises**, plus server thermal throttling above a
  temperature threshold. This is what turns a heat wave into a control problem rather than merely
  an expensive day.

Constraints are enforced *in the environment*, not merely penalised. A constraint audit over 30
random-action episodes confirms SOC, fleet-size, grid-limit and backlog invariants hold no matter
what the agent requests.

## The MDP

- **State** — 8 discretised features (time of day, workload, price, carbon intensity, renewable
  availability, battery SOC, hall temperature, flexible backlog) encoded into one integer.
  46,080 nominal states; Monte Carlo reached 7,805 of them in training, visiting 91,359
  state-action pairs an average of 33 times each.
- **Action** — 18 composite actions: provisioning setpoint (3) × flexible release (2) ×
  battery command (3). Kept deliberately compact, because every extra action is paid for in
  sample efficiency.
- **Reward** — negative weighted sum of normalised cost, carbon, SLA breach, thermal breach and
  battery degradation. Each term is divided by a reference magnitude so the weights are
  dimensionless and comparable.

Why discretise? Tabular Monte Carlo estimates each state-action value by averaging returns, which
requires visiting each pair many times. Continuous state would mean every pair is visited once,
and the mean of a single return is useless. The cost is aliasing, which caps achievable
performance — an honest limitation, discussed in the notebook.

## Algorithms

All implemented from scratch on a shared base class; they differ only in the update rule.

| | Update timing | Target | Policy |
|---|---|---|---|
| Monte Carlo | end of episode | observed return `G_t` | on-policy |
| SARSA | every step | `r + γQ(s',a')` | on-policy |
| Q-learning | every step | `r + γ max_a' Q(s',a')` | off-policy |

Baselines: **Static** (peak-sized fleet, no energy management), **Greedy-Cost** (enumerates all
actions each step, keeps the best *immediate* reward — the RL objective with a one-step horizon,
which isolates the value of lookahead), and **Rule-Based** (a tuned expert controller: track
demand, run flexible work when power is cheap/clean/sunny, charge on surplus, discharge into
peaks, back off when hot).

## Experimental design

The seed space is partitioned into three **disjoint** ranges — training, validation, test. Because
a day is a deterministic function of its seed, this guarantees no test day was seen during
training or tuning. Hyperparameters are selected on validation days only. All policies are
evaluated on the *same* test days, enabling paired statistical tests — which matter enormously
here, since day-to-day variation dwarfs the differences between policies.

---

## Selected findings

**Cost–carbon trade-off.** Six Monte Carlo policies were trained, identical except for the carbon
weight. Raising it from 0 to 8 cut emissions by up to **97.3 kg/day (12.4%)** for a **6.1%** cost
increase. The frontier is non-linear: implied abatement cost ranges from $0.16 to $0.31 per
kgCO₂e depending on where you sit on it, and the strongest setting (w=8) buys nothing further
over w=4.

**Ablations.** Removing on-site solar is overwhelmingly the most damaging change
(**+93.2%** on the common dollar objective), followed by removing workload shifting (**+19.3%**,
almost entirely through a 7× increase in SLA breaches) and the battery (**+9.3%**). Removing the
carbon objective (+1.5%) and the thermal penalty (+0.9%) have small effects. In the shorter
`QUICK_RUN` these last two came out slightly *negative* — within retraining noise — and only
resolve to the correct sign at the full budget, which is a useful reminder of how much
run-to-run variance independently trained tabular policies carry.

**Stress testing.** Under six distribution shifts never seen in training, all policies degrade.
The learned policies degrade **more than the rule-based controller under heat waves specifically**
(Monte Carlo 2.42× its normal-day reward vs 1.53× for rule-based). This traces directly to state
coverage: the agent rarely encounters a hot hall during training, so it has no learned response —
a point confirmed in the interpretability section, where hand-picked heat-wave states turn out
never to have been visited at all. The rule-based controller computes its response from the
continuous observation and needs no coverage.

**Risk.** Over 800 independent days, Monte Carlo's cost has mean $253.15 (95% CI [244.47,
261.83]), median $224.20, 5th percentile $96.90 and 95th percentile $504.09. The tail matters:
its bad-day SLA breach (p95 = 321 unit-steps) is far worse than the rule-based controller's
(p95 = 49), which is the clearest statement of the trade it is making.

**Optimisation benchmark.** Each of 28 test days was also solved as a linear program with perfect
foresight. Monte Carlo lands **27.1%** above that bound, the rule-based controller 24.8%, SARSA
32.5%, Q-learning 36.3%. The LP is a *relaxation* — continuous fleet, steady-state cooling, all
work always served — so its objective is an approximate lower bound and these ratios **overstate**
the true optimality gap. It is a yardstick, not a competitor.

---

## Limitations

- **Synthetic throughout.** Signals come from parametric stochastic models chosen to be plausible,
  not fitted to measurements. The carbon-intensity model in particular is a synthetic generation
  mix, not a measurement of any real balancing area.
- **First-order physics.** Linear server power, single lumped thermal capacitance, no airflow, hot
  spots, humidity or chiller staging; the battery ignores temperature, calendar ageing and
  depth-of-discharge non-linearity.
- **Discretisation caps performance.** Binning aliases genuinely different situations into one
  state, and no training budget fixes that.
- **Tabular RL does not scale.** This works because the state and action spaces were kept small
  deliberately. A real facility needs function approximation.
- **Perfect observation.** No sensor noise, forecast error, actuator delay or failures.
- **Monte Carlo's episode-level updates are a real cost**, measured here in this environment only.
- **Not a deployable controller.** No safety envelope, no fallback, no validation against a
  physical facility.

## Skills demonstrated

Reinforcement learning (Monte Carlo control, SARSA, Q-learning, MDP design, ε-greedy exploration,
state discretisation) · multi-objective and constrained optimisation · stochastic simulation and
scenario design · convex optimisation with CVXPY · experimental design with disjoint
train/validation/test partitions · statistical analysis (paired inference, effect sizes, tail-risk
percentiles) · energy-systems and thermal modelling · Python, NumPy, pandas, SciPy, Matplotlib,
Gradio.
