# Stage Gate MMDP Zero-Denominator PBRS Diagnostic (`LearnMAA2C-GT`)

This report documents the codebase inspection and linear-system diagnostic checking whether there exists a Potential-Based Reward Shaping (PBRS) function $\Phi : \mathcal{S} \to \mathbb{R}$ that drives the denominator of learnability to zero in `StageGateMMDP-v0` under the tabular `learnmaa2c_gt` implementation.

Diagnostic script: [zero_denominator_diagnostic.py](../scripts/analysis/zero_denominator_diagnostic.py) (`--env stage_gate`)

---

## 1. Codebase Inspection

### 1.1 Stage Gate MMDP Environment

Sources: [stage_gate_mmdp.py](../src/envs/stage_gate_mmdp.py), [stage_gate_mmdp.yaml](../src/config/envs/stage_gate_mmdp.yaml), [default.yaml](../src/config/default.yaml), [gymma.py](../src/envs/gymma.py), [stage_gate_mmdp.py (dynamics adapter)](../src/utils/dynamics_adapters/stage_gate_mmdp.py), [stage_gate_mmdp.py (reward oracle)](../src/utils/reward_oracles/stage_gate_mmdp.py).

- **Default parameters:**
  - Number of agents: $N = 16$ (`n_agents: 16` in [stage_gate_mmdp.yaml](../src/config/envs/stage_gate_mmdp.yaml#L9); `time_limit: 50` as a collection cutoff).
  - Discount factor: $\gamma = 0.99$ ([default.yaml](../src/config/default.yaml#L43), not overridden in [learnmaa2c_gt_stage_gate_mmdp.yaml](../src/config/algs/learnmaa2c_gt_stage_gate_mmdp.yaml)).
- **State space $\mathcal{S}$:**
  $$\mathcal{S} = \{0, 1, \dots, N-1, N\}, \quad |\mathcal{S}| = N + 1 \text{ ($17$ for $N=16$)}$$
  where $\mathcal{S}_{nt} = \{0, \dots, N-1\}$ are non-terminal stages, initial state is $s_0 = 0$ ($\rho_0(0) = 1$), and $s_{\text{term}} = N$ is the terminal goal state.
- **Action spaces:**
  - Per-agent action space: $\mathcal{A}^i = \{0, 1, \dots, N-1\}$, $|\mathcal{A}^i| = N$ ($16$ for $N = 16$).
  - Joint peer action space: $\mathcal{A}^{-i} = \prod_{j \neq i} \mathcal{A}^j$, $|\mathcal{A}^{-i}| = N^{N-1}$ ($16^{15}$ for $N = 16$).
- **Transition tensor $P(s' \mid s, a^i, a^{-i})$:**
  Deterministic. At each non-terminal state $s \in \mathcal{S}_{nt}$, only the single active agent $s$ affects the transition:
  $$P(s' \mid s, \mathbf{a}) = \begin{cases}
  1 & \text{if } s < N,\; a^s = s,\; s' = s + 1 \\
  1 & \text{if } s < N,\; a^s \neq s,\; s' = s \\
  1 & \text{if } s = N,\; s' = N \\
  0 & \text{otherwise.}
  \end{cases}$$
- **Reward function $R(s, a^i, a^{-i})$:**
  [`StageGateMMDP.reward`](../src/envs/stage_gate_mmdp.py#L139-L149) gives `1.0` per agent iff $s = N - 1$ and $a^{N-1} = N - 1$, and `0.0` otherwise. With `common_reward=True` and default `reward_scalarisation="sum"` ([default.yaml](../src/config/default.yaml#L7-L8), [`GymmaWrapper`](../src/envs/gymma.py#L70-L74), [`StageGateMMDPRewardOracle`](../src/utils/reward_oracles/stage_gate_mmdp.py#L62-L65)):
  $$R(s, \mathbf{a}) = \begin{cases}
  R_{\text{goal}} & \text{if } s = N - 1 \text{ and } a^{N-1} = N - 1 \\
  0 & \text{otherwise,}
  \end{cases}$$
  where $R_{\text{goal}} = N = 16.0$ under `"sum"` scalarisation (or $1.0$ under `"mean"`), and $R(N, \mathbf{a}) = 0$.

### 1.2 Learnability Calculation in `learnmaa2c_gt`

Sources: [`LearnabilityPotentialSolver`](../src/utils/learnability_pbrs.py#L30-L267) and [`LearnMAA2CGTLearner`](../src/learners/learnmaa2c_gt_learner.py#L23-L184).

1. **Per-agent vs. shared $\Phi$:** PBRS is **per-agent** ($\Phi^i: \mathcal{S} \to \mathbb{R}$, stored in `self.Phi` with shape `(n_agents, |S|)`). [`LearnabilityPotentialSolver.solve`](../src/utils/learnability_pbrs.py#L169-L252) solves an independent Generalized Eigenvalue Problem (GEP) $\tilde{A}_i \mathbf{x}_i = \lambda_i (\tilde{B}_i + \epsilon I)\mathbf{x}_i$ (`gep_eps = 1e-6`) for each agent $i$, fixing $\Phi^i(s_{\text{term}}) = 0.0$.
2. **Expected vs. sampled shaped rewards:** Both the GEP operator $\tilde{L} = [\gamma P - E \mid \mathbf{r}_{\text{MMDP}}]$ and [`LearnMAA2CGTLearner._shaped_rewards`](../src/learners/learnmaa2c_gt_learner.py#L77-L94) use **exact model-expected** shaped rewards:
   $$\bar{R}^i(s, \mathbf{a}) = R(s, \mathbf{a}) + \gamma \mathbb{E}_{s' \sim P(\cdot \mid s, \mathbf{a})}[\Phi^i(s')] - \Phi^i(s), \qquad \Phi^i(N) = 0.$$
3. **Differences from the general linear-system formulation:**
   - `learnmaa2c_gt` uses the transient MDP over $\mathcal{S}_{nt}$ with $\Phi^i(N) = 0$ fixed, and reduces each state $s$ to its active-agent action set $\mathcal{A}_{\text{eff}}(s) = \mathcal{A}^s$ ($256$ effective rows for $N=16$).
   - The GEP denominator matrix $\tilde{B}_i = \tilde{L}^T M_{-i} \tilde{L}$ weights per-state conditional peer variance by discounted state occupancy $d^\pi_s(s)$ and adds $\epsilon I$ (`gep_eps = 1e-6`). Under full policy support ($d^\pi_s(s) > 0, \pi > 0$), $\mathbf{x}_i^T \tilde{B}_i \mathbf{x}_i = 0$ holds if and only if $\bar{R}^i(s, a^i, a^{-i})$ is independent of $a^{-i}$ for all $(s, a^i)$.

---

## 2. Linear System Formulation

For fixed agent $i$, $\bar{R}^i(s, a^i, a^{-i})$ is independent of $a^{-i}$ iff for every $s \in \mathcal{S}$, $a^i \in \mathcal{A}^i$, and $a^{-i} \neq a_0^{-i}$ (with fixed reference $a_0^{-i}$):

$$\gamma \sum_{s' \in \mathcal{S}} \Big( P(s' \mid s, a^i, a^{-i}) - P(s' \mid s, a^i, a_0^{-i}) \Big) \Phi(s') = R(s, a^i, a_0^{-i}) - R(s, a^i, a^{-i})$$

Writing this as $M \boldsymbol{\Phi} = \mathbf{r}$:
- For $N = 16$, full enumeration would have $|\mathcal{A}^{-i}| - 1 = 16^{15} - 1$ peer rows per $(s, a^i)$. Since inactive agents affect neither $P$ nor $R$, [zero_denominator_diagnostic.py](../scripts/analysis/zero_denominator_diagnostic.py) builds the exact deduplicated active-agent system:
  - For $s = i$ and $s = N$, no peer affects $P$ or $R$, so all peer-difference rows are identically $0 \cdot \boldsymbol{\Phi} = 0$ ($0$ non-trivial rows in deduplicated form).
  - For $s \in \{0, \dots, N-1\} \setminus \{i\}$, only peer $s$ is active, giving $N \times (N - 1) = 16 \times 15 = 240$ rows per state ($3600$ rows total across the $15$ peer-dependent states).
- On $N = 3$, the script cross-checked the deduplicated system (`(12, 4)`) directly against literal full enumeration (`(96, 4)`) and verified identical ranks (`rank(M) = rank([M|r]) = 2`) and identical least-squares solutions ($\max |\boldsymbol{\Phi}^*_{\text{lit}} - \boldsymbol{\Phi}^*_{\text{eff}}| = 8.88 \times 10^{-16}$).
- Both parameterizations are tested below with tolerance `tol = 1e-9`:
  1. **Unconstrained $\Phi: \mathcal{S} \to \mathbb{R}$** ($N + 1 = 17$ unknowns).
  2. **`learnmaa2c_gt` transient convention $\Phi(N) = 0$** ($N = 16$ unknowns).

---

## 3. Diagnostic Results ($N = 16$, $\gamma = 0.99$, `scalarisation='sum'`)

### 3.1 All States Jointly — Unconstrained $\Phi$ (`M.shape = (3600, 17)`)

| Agent $i$ | `rank(M)` | `rank([M\|r])` | $\mathbf{r} \in \text{col}(M)$ | $\|M\boldsymbol{\Phi}^* - \mathbf{r}\|_2$ | $\|M\boldsymbol{\Phi}^* - \mathbf{r}\|_\infty$ | Max peer var | Ego var at $s=i$ |
|---:|---:|---:|:---:|---:|---:|---:|---:|
| 0 | 15 | 15 | True | `6.17e-14` | `7.11e-15` | `6.55e-15` | `1.000000` |
| 1 | 15 | 15 | True | `4.17e-14` | `6.66e-15` | `6.66e-15` | `1.066667` |
| 2 | 15 | 15 | True | `4.21e-14` | `4.66e-15` | `4.66e-15` | `1.142857` |
| 3 | 15 | 15 | True | `5.07e-14` | `8.88e-15` | `9.33e-15` | `1.230769` |
| 4 | 15 | 15 | True | `3.78e-14` | `5.33e-15` | `5.33e-15` | `1.333333` |
| 5 | 15 | 15 | True | `5.05e-14` | `1.07e-14` | `1.09e-14` | `1.454545` |
| 6 | 15 | 15 | True | `5.10e-14` | `1.13e-14` | `1.13e-14` | `1.600000` |
| 7 | 15 | 15 | True | `7.15e-14` | `1.07e-14` | `1.04e-14` | `1.777778` |
| 8 | 15 | 15 | True | `1.62e-14` | `2.22e-15` | `2.22e-15` | `2.000000` |
| 9 | 15 | 15 | True | `2.47e-14` | `3.55e-15` | `3.55e-15` | `2.285714` |
| 10 | 15 | 15 | True | `1.61e-13` | `2.31e-14` | `2.35e-14` | `2.666667` |
| 11 | 15 | 15 | True | `6.18e-14` | `1.07e-14` | `1.07e-14` | `3.200000` |
| 12 | 15 | 15 | True | `1.43e-14` | `3.11e-15` | `3.11e-15` | `4.000000` |
| 13 | 15 | 15 | True | `7.11e-15` | `1.78e-15` | `1.78e-15` | `5.333333` |
| 14 | 15 | 15 | True | `2.13e-14` | `5.33e-15` | `6.22e-15` | `8.000000` |
| 15 | 15 | 15 | True | `0.00e+00` | `0.00e+00` | `0.00e+00` | `16.000000` |

Representative least-squares potentials $\boldsymbol{\Phi}^*$:
- Agent `0`: `[0, 1.0101, ..., 1.0101, -15.1515]` ($\frac{16}{0.99 \times 16}$ on $s=1\dots 15$, $\Phi^*(16) = \Phi^*(15) - \frac{16}{0.99}$)
- Agent `14`: `[0, ..., 0, 8.0808, -8.0808]`
- Agent `15`: `[0, ..., 0]`

### 3.2 All States Jointly — `learnmaa2c_gt` Convention $\Phi(16)=0$ (`M.shape = (3600, 16)`)

Also cross-checked against [`LearnabilityPotentialSolver`](../src/utils/learnability_pbrs.py#L30-L267) under a uniform full-support policy ($\pi^j(a^j \mid s) = 1/16$):

| Agent $i$ | `rank(M)` | `rank([M\|r])` | $\mathbf{r} \in \text{col}(M)$ | $\|M\boldsymbol{\Phi}^* - \mathbf{r}\|_2$ | $\|M\boldsymbol{\Phi}^* - \mathbf{r}\|_\infty$ | Max peer var | Ego var ($s=i$) | $\mathbf{x}^{*T} \tilde{A}_i \mathbf{x}^*$ | $\mathbf{x}^{*T} \tilde{B}_i \mathbf{x}^*$ | Solver $\lambda_{\max}$ (`status`) |
|---:|---:|---:|:---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 15 | 15 | True | `3.79e-13` | `4.97e-14` | `4.97e-14` | `16.000000` | `4.173913e+00` | `-2.287732e-16` | `1.705417e+04` (`accepted`) |
| 1 | 15 | 15 | True | `1.32e-13` | `1.78e-14` | `1.78e-14` | `16.000000` | `3.593195e+00` | `-3.919424e-16` | `7.868981e+03` (`accepted`) |
| 2 | 15 | 15 | True | `2.16e-13` | `3.55e-14` | `3.55e-14` | `16.000000` | `3.093272e+00` | `1.686642e-15` | `4.865827e+03` (`accepted`) |
| 3 | 15 | 15 | True | `1.70e-13` | `2.13e-14` | `2.13e-14` | `16.000000` | `2.662904e+00` | `6.111834e-17` | `3.404950e+03` (`accepted`) |
| 4 | 15 | 15 | True | `1.24e-13` | `1.95e-14` | `1.95e-14` | `16.000000` | `2.292413e+00` | `-3.930638e-16` | `2.559183e+03` (`accepted`) |
| 5 | 15 | 15 | True | `1.07e-13` | `1.42e-14` | `1.42e-14` | `16.000000` | `1.973468e+00` | `-6.162299e-16` | `2.020230e+03` (`accepted`) |
| 6 | 15 | 15 | True | `5.86e-14` | `7.11e-15` | `7.11e-15` | `16.000000` | `1.698899e+00` | `-3.919424e-16` | `1.656795e+03` (`accepted`) |
| 7 | 15 | 15 | True | `1.05e-13` | `2.31e-14` | `2.31e-14` | `16.000000` | `1.462530e+00` | `-3.919424e-16` | `1.404263e+03` (`accepted`) |
| 8 | 15 | 15 | True | `1.00e-13` | `1.78e-14` | `1.78e-14` | `16.000000` | `1.259048e+00` | `2.254089e-16` | `1.228172e+03` (`accepted`) |
| 9 | 15 | 15 | True | `2.01e-13` | `3.02e-14` | `3.02e-14` | `16.000000` | `1.083876e+00` | `7.205235e-16` | `1.110097e+03` (`accepted`) |
| 10 | 15 | 15 | True | `1.42e-14` | `3.55e-15` | `3.55e-15` | `16.000000` | `9.330758e-01` | `1.687763e-16` | `1.042289e+03` (`accepted`) |
| 11 | 15 | 15 | True | `2.56e-14` | `5.33e-15` | `5.33e-15` | `16.000000` | `8.032566e-01` | `2.786772e-16` | `1.027666e+03` (`accepted`) |
| 12 | 15 | 15 | True | `4.60e-14` | `8.88e-15` | `8.88e-15` | `16.000000` | `6.914991e-01` | `1.654120e-16` | `1.088020e+03` (`accepted`) |
| 13 | 15 | 15 | True | `1.00e-14` | `1.78e-15` | `1.78e-15` | `16.000000` | `5.952906e-01` | `1.676549e-16` | `1.302935e+03` (`accepted`) |
| 14 | 15 | 15 | True | `7.11e-15` | `1.78e-15` | `1.78e-15` | `16.000000` | `5.124675e-01` | `-5.607187e-19` | `2.087920e+03` (`accepted`) |
| 15 | 15 | 15 | True | `0.00e+00` | `0.00e+00` | `0.00e+00` | `16.000000` | `4.411677e-01` | `0.000000e+00` | `4.412760e+05` (`accepted`) |

Exact potential under $\Phi(16) = 0$:
$$\Phi^*_i(s) = \begin{cases}
0 & \text{if } s \le i \text{ or } s = 16, \\
\dfrac{R_{\text{goal}}}{\gamma} = \dfrac{16}{0.99} \approx 16.1616 & \text{if } i < s \le 15.
\end{cases}$$

### 3.3 Each State $s$ Individually

For every agent $i \in \{0, \dots, 15\}$ and every state $s \in \{0, \dots, 16\}$:
- At $s = i$ and $s = 16$: no peer affects transitions or rewards; `shape = (0, 17)` (or `(0, 16)`), `rank(M_s) = rank([M_s | r_s]) = 0`, residual `0.00e+00`.
- At $s \in \{0, \dots, 14\} \setminus \{i\}$: `shape = (240, 17)` (or `(240, 16)`), `rank(M_s) = rank([M_s | r_s]) = 1`, `res_l2 = 0.00e+00`, `res_inf = 0.00e+00`.
- At $s = 15$ (when $i \neq 15$): `shape = (240, 17)` (or `(240, 16)`), `rank(M_s) = rank([M_s | r_s]) = 1`, `res_l2 = 2.13e-14`, `res_inf = 5.33e-15`.

Every individual state system is consistent (`r_s in col(M_s)` is `True` for all $s$ and all $i$).

---

## 4. Conclusion and Structural Explanation

**Conclusion:** `StageGateMMDP-v0` satisfies the **exact zero-denominator condition globally** (across all states jointly, as well as for each state individually) for **every agent $i$**, under both unconstrained $\Phi: \mathcal{S} \to \mathbb{R}$ and `learnmaa2c_gt`'s $\Phi(N) = 0$ convention, while keeping the **numerator strictly positive** (non-degenerate).

**Why this happens:**
1. At each non-terminal stage $s \in \{0, \dots, N-1\}$, only agent $s$ affects transitions and rewards.
2. Thus, for a fixed agent $i$:
   - At $s = i$, peers have zero influence ($M^{(i)} = 0, \mathbf{r}^{(i)} = 0$), so **no constraint links $\Phi(i)$ and $\Phi(i+1)$**.
   - At $s \in \{0, \dots, N-2\} \setminus \{i\}$, peer $s$ switches $s \to s$ vs. $s \to s+1$ with zero base reward difference, enforcing $\Phi(s+1) = \Phi(s)$.
   - At $s = N-1$ (for $i \neq N-1$), peer $N-1$ switches $N-1 \to N-1$ (reward $0$) vs. $N-1 \to N$ (reward $R_{\text{goal}}$), enforcing $\gamma(\Phi(N) - \Phi(N-1)) = -R_{\text{goal}}$.
3. Because $s = i$ breaks the chain $\Phi(0) = \dots = \Phi(i)$ from $\Phi(i+1) = \dots = \Phi(N-1) = \Phi(N) + R_{\text{goal}}/\gamma$, agent $i$'s PBRS can hold $\Phi(s)$ constant on $\{0, \dots, i\}$ and constant (higher by $R_{\text{goal}}/\gamma$) on $\{i+1, \dots, N-1\}$. This eliminates all peer-induced variance at every state $s \neq i$ while teleporting the full goal reward $R_{\text{goal}}$ back to agent $i$'s sole active stage $s = i$ ($\bar{R}^i(i, i, \cdot) - \bar{R}^i(i, a^i \neq i, \cdot) = R_{\text{goal}}$ when $\Phi(N)=0$).
