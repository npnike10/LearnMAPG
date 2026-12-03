# Specification: Learnability-Maximized State-Based PBRS for MAA2C (`LearnMAA2C-GT`)

This is the detailed algorithm specification supplied for this implementation.
The numbered sections are the implementation's source of truth. Repository
integration decisions agreed during planning are recorded separately at the end.
For commands and everyday usage, see [the usage guide](LEARNMAA2C_GT.md).

## Objective

Create a new algorithm, **`LearnMAA2C-GT`**, which replaces Difference Rewards in the existing `Dr.MAA2C-GT` (`drmaa2c_gt_learner.py`) algorithm with a **Learnability-Maximized State-Based Potential-Based Reward Shaping (PBRS)** module formulated over the **Transient MDP** (non-terminal states $\mathcal{S}_{nt}$).

Just like `Dr.MAA2C-GT`, `LearnMAA2C-GT`:

1. Uses the existing `RewardOracle` (`src/utils/reward_oracles/`) untouched to query true MMDP rewards $R(s, \mathbf{a})$.
2. Uses the existing shared critic architecture (`centralV.py`) that outputs per-agent value estimates conditioned on agent identity, and trains it against **per-agent shaped rewards** $r_{\text{shaped}}^i$ (replacing the per-agent difference rewards $D_i$).
3. At each training iteration, formulates the linear algebra over the non-terminal states $\mathcal{S}_{nt}$ ($|\mathcal{S}_{nt}| = |\mathcal{S}| - 1$) to remove the terminal state from the GEP and prevent singular denominator matrices, solves the analytical Generalized Eigenvalue Problem (GEP) **for each agent $i \in \{0, \dots, n_{\text{agents}}-1\}$ separately** to find the agent-specific non-terminal state potential vector of length $|\mathcal{S}_{nt}|$, and inserts $0.0$ at the terminal state's index to reconstruct the full $|\mathcal{S}|$ vector $\boldsymbol{\Phi}_i \in \mathbb{R}^{|\mathcal{S}| \times 1}$ for use in the environment.

## 0. Architectural Modularity (Avoiding Environment Hardcoding & Exponential Blowup)

### 0.1 Keep `RewardOracle` Untouched & Add a Modular `TabularDynamicsAdapter`

Do **not** modify the existing `RewardOracle` contract (`evaluate(states, joint_actions)`). Instead, create a modular dynamics/structure adapter registry (e.g., in `src/utils/dynamics_adapters/`) so `LearnMAA2C-GT` remains completely environment-agnostic while exploiting structure when available.

Why this is necessary:

- In a general tabular MMDP with $N$ agents, the joint action space has size $|\mathcal{A}| = \prod_{i=1}^N |\mathcal{A}_i|$.
- For small environments (e.g., 2-agent matrix games), $|\mathcal{A}|$ is small and all non-terminal joint state-action pairs $(s, \mathbf{a}) \in \mathcal{S}_{nt} \times \mathcal{A}$ (row dimension $|\mathcal{S}_{nt}||\mathcal{A}|$) can be enumerated directly.
- For environments like `StageGateMMDP` ($N=16, |\mathcal{A}_i|=16$), $|\mathcal{A}| = 16^{16} \approx 1.84 \times 10^{19}$, which cannot be enumerated naively. However, at any non-terminal state $s \in \mathcal{S}_{nt}$, the transition $P(s' \mid s, \mathbf{a})$ and reward $R(s, \mathbf{a})$ only depend on a subset of **active agents** $\mathcal{I}_{\text{active}}(s) \subseteq \{0, \dots, N-1\}$ (in `StageGateMMDP`, $\mathcal{I}_{\text{active}}(s) = \{s\}$ for all $s \in \mathcal{S}_{nt} = \{0, \dots, N-1\}$).
- Because inactive agents ($j \notin \mathcal{I}_{\text{active}}(s)$) have zero effect on $P(s' \mid s, \mathbf{a})$ and $R(s, \mathbf{a})$ at state $s$, marginalizing over inactive agents' independent policies $\pi^j(a^j \mid s)$ sums their probabilities to $1$ ($\sum_{a^j} \pi^j(a^j \mid s) = 1$).
- Therefore, replacing the full joint action space $\mathcal{A}$ at each non-terminal state $s \in \mathcal{S}_{nt}$ with the **effective active action space** $\mathcal{A}_{\text{eff}}(s) = \prod_{j \in \mathcal{I}_{\text{active}}(s)} \mathcal{A}_j$ yields the **100% mathematically exact** analytical state occupancy $d^\pi_s$ and **100% mathematically exact** GEP matrices $\tilde{A}_i$ and $\tilde{B}_i$, while reducing row dimensions from $|\mathcal{S}_{nt}||\mathcal{A}|$ to $K_{\text{eff}} = \sum_{s \in \mathcal{S}_{nt}} |\mathcal{A}_{\text{eff}}(s)|$ (e.g., just $16 \times 16 = 256$ rows in `StageGateMMDP`!).

### 0.2 `TabularDynamicsAdapter` Interface

Create a clean base class `TabularDynamicsAdapter` that exposes the Transient MDP structure ($\mathcal{S}_{nt}$ vs full $\mathcal{S}$) and feeds into the GEP pipeline:

```python
class TabularDynamicsAdapter:
    """Environment-agnostic interface providing tabular state space, non-terminal
    state indices S_nt, terminal state index, initial distribution over S_nt,
    and transient transition dynamics (full joint-action or active-agent factored).
    """
    def get_num_states(self) -> int:
        """Return total number of states |S| (including terminal state)."""
        raise NotImplementedError

    def get_non_terminal_states(self) -> list[int]:
        """Return ordered list of non-terminal state indices S_nt (length |S_nt| = |S| - 1)."""
        raise NotImplementedError

    def get_terminal_state(self) -> int:
        """Return the terminal state index (e.g., N in StageGateMMDP)."""
        raise NotImplementedError

    def get_initial_state_distribution(self) -> np.ndarray:
        """Return initial state distribution rho_0 over non-terminal states, shape (|S_nt|, 1)."""
        raise NotImplementedError

    def get_active_agents_per_state(self) -> dict[int, list[int]]:
        """Return a dict mapping each non-terminal state s in S_nt -> list of active agent
        indices I_active(s) whose actions affect transitions and rewards at state s.
        If all agents are active in all non-terminal states (general full-enumeration mode),
        return {s: list(range(n_agents)) for s in S_nt}.
        """
        raise NotImplementedError

    def get_effective_transitions_and_rewards(
        self, reward_oracle: Any
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Construct the transient state-action transition matrix P, indicator matrix E,
        and base reward vector r_MMDP over active, non-terminal state-action pairs
        k = (s, a_eff) for s in S_nt, dropping the terminal state column from P and E,
        and querying `reward_oracle.evaluate(...)` for r_MMDP.

        Returns:
            P: shape (K_eff, |S_nt|) where P[k, s'] = P(s' | s, a_eff) for s, s' in S_nt
            E: shape (K_eff, |S_nt|) where E[k, s''] = 1 if s'' == s else 0 for s, s'' in S_nt
            r_mmdp: shape (K_eff, 1) where r_mmdp[k, 0] = R(s, a_eff) for s in S_nt
        """
        raise NotImplementedError

    def states_to_indices(self, state_batch: th.Tensor) -> th.Tensor:
        """Convert batch of state observations (e.g., one-hot vectors) to integer state indices in {0, ..., |S|-1}."""
        raise NotImplementedError
```

- **When all agents are active in all non-terminal states** ($\mathcal{I}_{\text{active}}(s) = \{0, \dots, N-1\}$ for $s \in \mathcal{S}_{nt}$), $\mathcal{A}_{\text{eff}}(s) = \mathcal{A}$ and $K_{\text{eff}} = |\mathcal{S}_{nt}||\mathcal{A}|$, which executes the full joint-action enumeration over $\mathcal{S}_{nt}$ verbatim.
- **When only a subset of agents is active at state $s \in \mathcal{S}_{nt}$** (such as `StageGateMMDP` where $\mathcal{I}_{\text{active}}(s) = \{s\}$ for $s \in \{0, \dots, N-1\}$), $K_{\text{eff}} = \sum_{s \in \mathcal{S}_{nt}} |\mathcal{A}_{\text{eff}}(s)| = N \cdot N$, avoiding the $16^{16}$ blowup while remaining **100% analytically identical** to full enumeration.
- Note on querying `reward_oracle.evaluate(states, joint_actions)`: When building $\mathbf{r}_{\text{MMDP}}$ for an effective action $a_{\text{eff}} \in \mathcal{A}_{\text{eff}}(s)$, fill inactive agents' actions with dummy action `0` (since inactive agents do not affect the reward at state $s$) and call `reward_oracle.evaluate(states, joint_actions)` once during initialization.

## 1. Ordering and Core Vectors (Transient MDP Formulation)

Let $\mathcal{S}$ be the full state space of size $|\mathcal{S}|$, and define $\mathcal{S}_{nt}$ as the non-terminal states ($|\mathcal{S}_{nt}| = |\mathcal{S}| - 1$; for `StageGateMMDP`, $\mathcal{S}_{nt} = \{0, 1, \dots, N-1\}$ and state $N$ is the terminal state).
In the general case, let $\mathcal{A}$ be the joint action space with flattened lexicographical order $k = s \cdot |\mathcal{A}| + a$ over $s \in \mathcal{S}_{nt}$, giving row dimension $|\mathcal{S}_{nt}||\mathcal{A}|$. In the modular effective representation, for each non-terminal state $s \in \mathcal{S}_{nt}$, let $\mathcal{A}_{\text{eff}}(s)$ be ordered lexicographically over the active agents $\mathcal{I}_{\text{active}}(s)$, with contiguous block offsets `row_start[s] : row_end[s]` of total row dimension $K_{\text{eff}} = \sum_{s \in \mathcal{S}_{nt}} |\mathcal{A}_{\text{eff}}(s)|$ (which equals $|\mathcal{S}_{nt}||\mathcal{A}|$ when all agents are active).

All matrices and vectors in the GEP must strictly use only the active, non-terminal state-action pairs for rows and non-terminal states $\mathcal{S}_{nt}$ for columns:

- **Base Reward Vector ($\mathbf{r}_{\text{MMDP}}$):** A column vector of shape $(K_{\text{eff}}, 1)$ (i.e., $(|\mathcal{S}_{nt}||\mathcal{A}|, 1)$ in full enumeration), containing rows only for active, non-terminal state-action pairs $s \in \mathcal{S}_{nt}$, where the $k$-th element is the true environment reward $R(s, a)$ obtained via `reward_oracle.evaluate(...)`.
- **Non-Terminal Per-Agent Potential Vector ($\boldsymbol{\Phi}_{i, nt}$):** For each agent $i \in \{0, \dots, n_{\text{agents}}-1\}$, an unknown column vector of length $|\mathcal{S}_{nt}|$, shape $(|\mathcal{S}_{nt}|, 1)$, containing agent $i$'s potential for each non-terminal state $s \in \mathcal{S}_{nt}$.
- **Reconstructed Full Per-Agent Potential Vector ($\boldsymbol{\Phi}_i$):** A column vector of shape $(|\mathcal{S}|, 1)$ obtained after solving the GEP by inserting $0.0$ at the terminal state's index into $\boldsymbol{\Phi}_{i, nt}$.

## 2. Analytical State Occupancy Computation (Over $\mathcal{S}_{nt}$)

Because we are in a tabular environment, compute the exact transient state occupancy distribution over non-terminal states $\mathcal{S}_{nt}$ at every training iteration analytically using the current policy distribution from `self.mac`.

**Inputs:**

- Transient transition probability matrix $P$ of shape $(K_{\text{eff}}, |\mathcal{S}_{nt}|)$ (i.e., $(|\mathcal{S}_{nt}||\mathcal{A}|, |\mathcal{S}_{nt}|)$ in full enumeration) representing $P(s' \mid s, \mathbf{a})$ for $s, s' \in \mathcal{S}_{nt}$ (dropping the terminal state column).
- Per-agent policy probabilities $\pi^i(a^i \mid s)$ of shape $(|\mathcal{S}_{nt}|, |\mathcal{A}_i|)$ for each agent $i \in \{0, \dots, n_{\text{agents}}-1\}$ at non-terminal states $s \in \mathcal{S}_{nt}$, obtained by running `self.mac` forward on all non-terminal states $s \in \mathcal{S}_{nt}$ (with unavailable actions masked and renormalized, matching `Dr.MAA2C-GT`).
  - From $\pi^i(a^i \mid s)$, form the effective joint policy $\boldsymbol{\pi}_{\text{eff}}(a_{\text{eff}} \mid s) = \prod_{j \in \mathcal{I}_{\text{active}}(s)} \pi^j(a^j \mid s)$ (which is $\boldsymbol{\pi}(\mathbf{a} \mid s)$ of shape $(|\mathcal{S}_{nt}|, |\mathcal{A}|)$ when all agents are active).
- Initial state distribution column vector $\rho_0$ of shape $(|\mathcal{S}_{nt}|, 1)$ over non-terminal states (for `StageGateMMDP`, $\rho_0[0] = 1.0$ and $0.0$ elsewhere).
- Discount factor $\gamma \in [0, 1)$.

**Step 1:** Construct the transient state-to-state transition matrix $P^{\boldsymbol{\pi}} \in \mathbb{R}^{|\mathcal{S}_{nt}| \times |\mathcal{S}_{nt}|}$ by marginalizing over actions at each non-terminal state $s \in \mathcal{S}_{nt}$:

$$P^{\boldsymbol{\pi}}_{s, s'} = \sum_{\mathbf{a}} \boldsymbol{\pi}(\mathbf{a} \mid s) P(s' \mid s, \mathbf{a}) = \sum_{a_{\text{eff}} \in \mathcal{A}_{\text{eff}}(s)} \boldsymbol{\pi}_{\text{eff}}(a_{\text{eff}} \mid s) P(s' \mid s, a_{\text{eff}})$$

**Step 2:** Compute the non-terminal state occupancy column vector $d^{\boldsymbol{\pi}}_s \in \mathbb{R}^{|\mathcal{S}_{nt}| \times 1}$ using the closed-form linear system solution (`np.linalg.solve` for numerical stability over explicit matrix inversion):

$$d^{\boldsymbol{\pi}}_s = (1-\gamma) \left( I_{|\mathcal{S}_{nt}|} - \gamma (P^{\boldsymbol{\pi}})^T \right)^{-1} \rho_0$$

**Step 3:** Compute the joint state-action occupancy $d^{\boldsymbol{\pi}}(s, a_{\text{eff}})$ for $s \in \mathcal{S}_{nt}$ via elementwise multiplication:

$$d^{\boldsymbol{\pi}}(s, a_{\text{eff}}) = d^{\boldsymbol{\pi}}_s(s) \cdot \boldsymbol{\pi}_{\text{eff}}(a_{\text{eff}} \mid s)$$

## 3. Define the Per-Agent Variance Matrices ($M_i$ and $M_{-i}$)

Because learnability is defined with respect to each individual agent $i$, both $M_i$ (Signal Variance Matrix) and $M_{-i}$ (Noise Variance Matrix) are **agent-dependent** and must be computed for each agent $i \in \{0, \dots, n_{\text{agents}}-1\}$.

Using the computed state occupancy over $\mathcal{S}_{nt}$, construct $M_i$ and $M_{-i}$ containing rows and columns **only for active, non-terminal state-action pairs** (dimension $|\mathcal{S}_{nt}||\mathcal{A}| \times |\mathcal{S}_{nt}||\mathcal{A}|$ in full enumeration, or $K_{\text{eff}} \times K_{\text{eff}}$ in effective active-agent form, block-diagonal with $|\mathcal{S}_{nt}|$ blocks—one block $M_i^{(s)}, M_{-i}^{(s)}$ per non-terminal state $s \in \mathcal{S}_{nt}$). Let $e_a$ denote the one-hot indicator column vector of length $|\mathcal{S}_{nt}||\mathcal{A}|$ (or $K_{\text{eff}}$) corresponding to a specific non-terminal $(s, a)$ pair:

**Signal Variance Matrix ($M_i$):**

$$M_{i} = \mathbb{E}_{s \sim d^\pi} \left[ \mathbb{E}_{\mathbf{a} \sim \boldsymbol{\pi}} \left[ \mathbb{E}_{b^i \sim \pi^i} \left[ (e_a - e_{b_i})(e_a - e_{b_i})^T \right] \right] \right]$$

*(where $a = (a^i, a^{-i})$ and $b_i = (b^i, a^{-i})$)*

**Noise Variance Matrix ($M_{-i}$):**

$$M_{-i} = \mathbb{E}_{s \sim d^\pi} \left[ \mathbb{E}_{\mathbf{a} \sim \boldsymbol{\pi}} \left[ \mathbb{E}_{b^{-i} \sim \pi^{-i}} \left[ (e_a - e_{b_{-i}})(e_a - e_{b_{-i}})^T \right] \right] \right]$$

*(where $a = (a^i, a^{-i})$ and $b_{-i} = (a^i, b^{-i})$)*

### Exact Block Construction for Each Non-Terminal State $s \in \mathcal{S}_{nt}$

For each non-terminal state $s \in \mathcal{S}_{nt}$, let the block rows/columns correspond to $a_{\text{eff}} \in \mathcal{A}_{\text{eff}}(s)$ of size $m_s = |\mathcal{A}_{\text{eff}}(s)|$. Because inactive agents $j \notin \mathcal{I}_{\text{active}}(s)$ do not change the row of $\tilde{L}$ at state $s$, the exact block matrices $M_i^{(s)}, M_{-i}^{(s)} \in \mathbb{R}^{m_s \times m_s}$ at state $s \in \mathcal{S}_{nt}$ simplify analytically as follows:

1. **Case A: Agent $i$ is NOT active at state $s$ ($i \notin \mathcal{I}_{\text{active}}(s)$):**
   - Varying agent $i$'s action $a^i \to b^i$ while holding $a^{-i}$ fixed does not change $a_{\text{eff}}$, so $e_{a_{\text{eff}}} - e_{b_{i,\text{eff}}} = \mathbf{0}$. Thus, the signal block is identically zero:

     $$M_i^{(s)} = \mathbf{0}_{m_s \times m_s}$$

   - Varying $a^{-i} \to b^{-i}$ varies all active agents in $\mathcal{I}_{\text{active}}(s)$ independently according to $\mathbf{p}_s = \boldsymbol{\pi}_{\text{eff}}(\cdot \mid s) \in \mathbb{R}^{m_s \times 1}$. Expanding $\mathbb{E}_{a_{\text{eff}}, b_{\text{eff}} \sim \mathbf{p}_s}[(e_{a_{\text{eff}}} - e_{b_{\text{eff}}})(e_{a_{\text{eff}}} - e_{b_{\text{eff}}})^T]$ yields:

     $$M_{-i}^{(s)} = 2 \, d^{\boldsymbol{\pi}}_s(s) \left( \operatorname{diag}(\mathbf{p}_s) - \mathbf{p}_s \mathbf{p}_s^T \right)$$

2. **Case B: Agent $i$ IS the ONLY active agent at state $s$ ($\mathcal{I}_{\text{active}}(s) = \{i\}$, as in `StageGateMMDP` for $s = i$):**
   - Varying $a^i \to b^i$ varies the sole active agent according to $\mathbf{p}_s = \pi^i(\cdot \mid s) \in \mathbb{R}^{m_s \times 1}$:

     $$M_i^{(s)} = 2 \, d^{\boldsymbol{\pi}}_s(s) \left( \operatorname{diag}(\mathbf{p}_s) - \mathbf{p}_s \mathbf{p}_s^T \right)$$

   - Varying $a^{-i} \to b^{-i}$ while holding $a^i$ fixed only varies inactive agents, so $e_{a_{\text{eff}}} - e_{b_{-i,\text{eff}}} = \mathbf{0}$. Thus, the noise block at state $s$ is identically zero:

     $$M_{-i}^{(s)} = \mathbf{0}_{m_s \times m_s}$$

3. **Case C: General Multi-Active-Agent State ($i \in \mathcal{I}_{\text{active}}(s)$ and $|\mathcal{I}_{\text{active}}(s)| > 1$, including full enumeration $\mathcal{I}_{\text{active}}(s) = \{0, \dots, N-1\}$):**
   - Partition the active agents at state $s$ into $(a^i, a^{-i}_{\text{eff}})$. Let $p_i(a^i) = \pi^i(a^i \mid s)$ and $p_{-i}(a^{-i}_{\text{eff}}) = \prod_{j \in \mathcal{I}_{\text{active}}(s) \setminus \{i\}} \pi^j(a^j \mid s)$.
   - Directly evaluate the exact expectation formulas over $\mathcal{A}_{\text{eff}}(s)$:
     - For $M_i^{(s)}$: for each fixed $a^{-i}_{\text{eff}}$ weighted by $d^{\boldsymbol{\pi}}_s(s) p_{-i}(a^{-i}_{\text{eff}})$, accumulate $2 \left(\operatorname{diag}(\mathbf{p}_i) - \mathbf{p}_i \mathbf{p}_i^T\right)$ into the sub-indices corresponding to $(\cdot, a^{-i}_{\text{eff}})$.
     - For $M_{-i}^{(s)}$: for each fixed $a^i$ weighted by $d^{\boldsymbol{\pi}}_s(s) p_i(a^i)$, accumulate $2 \left(\operatorname{diag}(\mathbf{p}_{-i}) - \mathbf{p}_{-i} \mathbf{p}_{-i}^T\right)$ into the sub-indices corresponding to $(a^i, \cdot)$.

Assemble $M_i = \operatorname{block\_diag}(M_i^{(0)}, \dots, M_i^{(|\mathcal{S}_{nt}|-1)})$ and $M_{-i} = \operatorname{block\_diag}(M_{-i}^{(0)}, \dots, M_{-i}^{(|\mathcal{S}_{nt}|-1)})$ of shape $(K_{\text{eff}}, K_{\text{eff}})$ (which is $(|\mathcal{S}_{nt}||\mathcal{A}|, |\mathcal{S}_{nt}||\mathcal{A}|)$ in full enumeration).

## 4. Construct the Linear Operators ($P$, $E$, $L$, $\tilde{L}$) Using Row & Column Reduction

Build the mapping matrices step-by-step over the non-terminal states $\mathcal{S}_{nt}$, dropping the terminal state rows and dropping the terminal state column to avoid dimensional mismatch and prevent singular denominator matrices (row dimension $K_{\text{eff}} = |\mathcal{S}_{nt}||\mathcal{A}|$ in full enumeration, or $\sum_{s \in \mathcal{S}_{nt}} |\mathcal{A}_{\text{eff}}(s)|$ in active-agent reduced form; column dimension $|\mathcal{S}_{nt}|$):

1. **Transition Matrix ($P$):** Shape $(K_{\text{eff}}, |\mathcal{S}_{nt}|)$ (i.e., $(|\mathcal{S}_{nt}||\mathcal{A}|, |\mathcal{S}_{nt}|)$ in full enumeration). Entry $P_{(s,a), s'} = P(s' \mid s, a)$ for $s \in \mathcal{S}_{nt}$ and $s' \in \mathcal{S}_{nt}$ (the terminal state column is dropped).
2. **Indicator Matrix ($E$):** Shape $(K_{\text{eff}}, |\mathcal{S}_{nt}|)$ (i.e., $(|\mathcal{S}_{nt}||\mathcal{A}|, |\mathcal{S}_{nt}|)$ in full enumeration). Entry $E_{(s,a), s''} = 1$ if $s'' = s$, else $0$, for $s, s'' \in \mathcal{S}_{nt}$ (the terminal state column is dropped).
3. **PBRS Operator ($L$):** Shape $(K_{\text{eff}}, |\mathcal{S}_{nt}|)$. Defined as:

   $$L = \gamma P - E$$

4. **Expanded Operator ($\tilde{L}$):** Shape $(K_{\text{eff}}, |\mathcal{S}_{nt}|+1)$. Append the non-terminal base reward vector $\mathbf{r}_{\text{MMDP}}$ of shape $(K_{\text{eff}}, 1)$ as the final column to $L$:

   $$\tilde{L} = [L \mid \mathbf{r}_{\text{MMDP}}]$$

*(Optimization note: Since $P$, $E$, and $\mathbf{r}_{\text{MMDP}}$ depend only on the environment and $\gamma$, $\tilde{L}$ is constant across training iterations and across agents, so it can be precomputed once at learner initialization.)*

## 5. Compute Per-Agent Numerator and Denominator Matrices ($\tilde{A}_i$ and $\tilde{B}_i$)

For each agent $i \in \{0, \dots, n_{\text{agents}}-1\}$, formulate the symmetric matrices for agent $i$'s Generalized Eigenvalue Problem (GEP), which now have size $(|\mathcal{S}_{nt}|+1) \times (|\mathcal{S}_{nt}|+1)$:

- **Numerator Matrix ($\tilde{A}_i$):** Shape $(|\mathcal{S}_{nt}|+1, |\mathcal{S}_{nt}|+1)$

  $$\tilde{A}_i = \tilde{L}^T M_i \tilde{L}$$

- **Denominator Matrix ($\tilde{B}_i$):** Shape $(|\mathcal{S}_{nt}|+1, |\mathcal{S}_{nt}|+1)$

  $$\tilde{B}_i = \tilde{L}^T M_{-i} \tilde{L}$$

**Regularization and Symmetry Safeguard:**

1. Symmetrize both matrices numerically to remove floating-point asymmetry before calling the eigensolver:

   $$\tilde{A}_i \leftarrow \frac{1}{2}(\tilde{A}_i + \tilde{A}_i^T), \qquad \tilde{B}_i \leftarrow \frac{1}{2}(\tilde{B}_i + \tilde{B}_i^T)$$

2. Add a user-configurable numerical regularization term $\epsilon I$ (default `gep_eps = 1e-6` in config/args) to $\tilde{B}_i$:

   $$\tilde{B}_{i, \text{reg}} = \tilde{B}_i + \epsilon I_{|\mathcal{S}_{nt}|+1}$$

   This guarantees $\tilde{B}_{i, \text{reg}}$ is strictly symmetric positive definite (SPD).

## 6. Solve the Generalized Eigenvalue Problem per Agent

**Numerical acceptance guard (agreed audit revision):** Before solving, estimate
the signal assembly scale using the same weighted blocks with covariance
subtractions replaced by additions and `tilde_L` replaced by its elementwise
absolute value. Let `S_i` be the sum of diagonal entries of this uncancelled
reference, and `D = max(1, K_eff, |S_nt| + 1)`. Define
`threshold_i = max(gep_signal_tol, 64 * np.finfo(np.float64).eps * D * S_i)`,
with configurable finite nonnegative `gep_signal_tol=1e-10`.
If `trace(tilde_A_i) <= threshold_i`, return zero potential for that agent
without solving. Otherwise, after the solve below, require
`u.T @ tilde_A_i @ u > threshold_i` for the selected Euclidean-unit eigenvector
`u`; failure returns zero potential rather than selecting another eigenvector.
Use distinct `zero_signal` and `unresolved_direction_signal` reasons. The
relative term is a conservative roundoff estimate, not a formal error bound;
the absolute floor deliberately breaks complete scale invariance. Setting it
to zero retains the relative check. This guard supersedes the earlier choice
to leave zero-signal eigenspaces untreated.

For each agent $i \in \{0, \dots, n_{\text{agents}}-1\}$, solve the symmetric-definite generalized eigenvalue problem of size $(|\mathcal{S}_{nt}|+1) \times (|\mathcal{S}_{nt}|+1)$:

$$\tilde{A}_i \mathbf{x}_i = \lambda_i \tilde{B}_{i, \text{reg}} \mathbf{x}_i$$

In Python, use **`scipy.linalg.eigh(tilde_A_i, tilde_B_i_reg)`** (do NOT use `scipy.linalg.eig`, which can return complex numbers due to numerical precision).
Because `scipy.linalg.eigh` returns eigenvalues in ascending order, extract the maximum eigenvalue `lambda_max = eigvals[-1]` and its corresponding eigenvector $\mathbf{x}_{i, \text{max}} = \text{eigvecs}[:, -1]$ of shape $(|\mathcal{S}_{nt}|+1,)$.

## 7. Scale Solution, Extract Non-Terminal $\boldsymbol{\Phi}_{i, nt}$, and Reconstruct Full $\boldsymbol{\Phi}_i$

Because the theoretical solution vector $\mathbf{x}_i$ assumes a trailing $1$ to properly scale the appended base reward column $\mathbf{r}_{\text{MMDP}}$, enforce this constraint on the raw eigenvector $\mathbf{x}_{i, \text{max}}$ for each agent $i$, extract the $|\mathcal{S}_{nt}|$ potentials, and reconstruct the full $|\mathcal{S}|$ vector:

1. **Check for Near-Zero Last Element (Safeguard & Warning):**
   Let `scale_val = x_i_max[-1]` and let `scale_tol = getattr(args, "gep_scale_tol", 1e-8)`.
   If `abs(scale_val) < scale_tol` (or if `eigh` raises `LinAlgError` or produces NaNs):
   - Print a clear, visible warning so the user is aware during training:

     ```python
     print(f"[LearnMAA2C-GT WARNING] Agent {i}: GEP eigenvector last element x[-1]={scale_val:.3e} is close to zero (< {scale_tol}). Falling back to zero potential Phi_{i} = 0 for this update.")
     ```

   - Set $\boldsymbol{\Phi}_{i, nt} = \mathbf{0}_{|\mathcal{S}_{nt}|}$.
2. **Scale (Normal Case):**
   Divide the entire vector by its last element:

   $$\mathbf{x}_i \leftarrow \frac{\mathbf{x}_{i, \text{max}}}{\mathbf{x}_{i, \text{max}}[-1]}$$

3. **Extract Non-Terminal Potentials:**
   Extract the first $|\mathcal{S}_{nt}|$ elements as the non-terminal state potential vector:

   $$\boldsymbol{\Phi}_{i, nt} = \mathbf{x}_i[:-1] \in \mathbb{R}^{|\mathcal{S}_{nt}|}$$

4. **Reconstruct Full $|\mathcal{S}|$ Potential Vector ($\boldsymbol{\Phi}_i$):**
   Manually insert `0.0` at the terminal state's index (`terminal_state_idx = adapter.get_terminal_state()`) and place $\boldsymbol{\Phi}_{i, nt}$ at `adapter.get_non_terminal_states()` to reconstruct the full potential vector $\boldsymbol{\Phi}_i \in \mathbb{R}^{|\mathcal{S}|}$ for use in the environment:

   ```python
   phi_full_i = np.zeros(num_states, dtype=np.float64)
   phi_full_i[non_terminal_states] = phi_nt_i
   phi_full_i[terminal_state_idx] = 0.0
   ```

Stack the reconstructed full potentials across all agents into a matrix/tensor `Phi` of shape $(n_{\text{agents}}, |\mathcal{S}|)$ where `Phi[i, s]` is $\Phi_i(s)$.

## 8. Apply Per-Agent $\boldsymbol{\Phi}_i$ in MAA2C Rewards

In `LearnMAA2C-GT` (`learnmaa2c_gt_learner.py`), replace the counterfactual difference reward computation (`_counterfactual_rewards`) of `Dr.MAA2C-GT` with the per-agent PBRS reward calculation, and feed the resulting per-agent shaped rewards into the critic targets and policy advantage calculations (training the shared `cv_critic` against these agent-indexed shaped rewards, exactly as `Dr.MAA2C-GT` does with difference rewards).

Use the **exact model expectation**, rather than the sampled successor
potential, for each replay state/action pair:

$$r^i_{\text{shaped}} = r_{\text{MMDP}} + \gamma \sum_{s'} P(s'\mid s,\mathbf a)\Phi_i(s') - \Phi_i(s).$$

The adapter maps full non-terminal state IDs and joint actions to effective row
indices through `state_actions_to_row_indices(states, actions)`. This preserves
the explicit non-terminal state order and active-agent order; inactive actions
do not affect the index. Return a long tensor on the input states' device, using
cached offsets and mixed-radix weights without iterating over batch elements.
The interface accepts integer IDs `[...]` and actions `[..., n_agents]` and
rejects terminal states and invalid action/state indices.

Crucially, **do not zero the expected successor potential based on a sampled
termination flag or a truncation**. The terminal contribution is already zero
in the transient operator, since the terminal column is omitted and its
potential is zero. Do not renormalize the transient transition rows or manually
enforce shift invariance. Keep raw observed replay rewards as the base reward.

```python
# Given batch of transitions:
# current_state_indices: shape (batch_size, seq_len) in {0, ..., |S|-1}
# joint_actions:         shape (batch_size, seq_len, n_agents)
# r_mmdp:                shape (batch_size, seq_len, 1) or (batch_size, seq_len, n_agents)
# Phi:                   shape (n_agents, |S|), with Phi[i, s_term] == 0.0

# Operate only on valid state/action pairs; zero-fill padding separately.
k = adapter.state_actions_to_row_indices(current_state_indices, joint_actions)
phi_nt = Phi[:, adapter.get_non_terminal_states()]
potential_difference = L @ phi_nt.T  # [K_eff, n_agents], L = gamma * P - E
r_shaped = r_mmdp + potential_difference[k]
```

For deterministic models, this equals `gamma * phi_next * (1 - terminated) -
phi_curr` to machine precision. For stochastic models it evaluates the exact
conditional expectation, including terminal probability mass, and need not
telescope pathwise; the shaping identity holds in expectation for a fixed
potential.

## 9. Implementation Deliverables & Verification Checklist

1. **Modular Dynamics Adapter (`src/utils/dynamics_adapters/`):**
   - Implement `TabularDynamicsAdapter` base interface and registry using the Transient MDP structure ($|\mathcal{S}_{nt}| = |\mathcal{S}| - 1$).
   - Implement `StageGateMMDPDynamicsAdapter` (leveraging $\mathcal{S}_{nt} = \{0, \dots, N-1\}$, terminal state $N$, and $\mathcal{I}_{\text{active}}(s) = \{s\}$ for $s \in \mathcal{S}_{nt}$, querying the existing `StageGateMMDPRewardOracle` for $\mathbf{r}_{\text{MMDP}}$).
   - Implement a general `FullEnumerationDynamicsAdapter` (where $\mathcal{I}_{\text{active}}(s) = \{0, \dots, N-1\}$ for $s \in \mathcal{S}_{nt}$, giving row dimension $|\mathcal{S}_{nt}||\mathcal{A}|$ and column dimension $|\mathcal{S}_{nt}|$) for small general tabular MMDPs.
2. **GEP Potential Solver Module:**
   - Implement Steps 1–7 cleanly in a dedicated, unit-testable helper class/function with GEP matrices $\tilde{A}_i, \tilde{B}_i$ of shape $(|\mathcal{S}_{nt}|+1, |\mathcal{S}_{nt}|+1)$ and full potential reconstruction of length $|\mathcal{S}|$.
   - Verify that on a small `StageGateMMDP` (e.g., $N=3$, so $|\mathcal{S}_{nt}|=3, |\mathcal{S}|=4$), running `StageGateMMDPDynamicsAdapter` (active-agent reduced path, $K_{\text{eff}} = 3 \times 3 = 9$ rows, $3$ columns) and `FullEnumerationDynamicsAdapter` (full joint-action enumeration path, $|\mathcal{S}_{nt}||\mathcal{A}| = 3 \times 3^3 = 81$ rows, $3$ columns) produce **identical** $d^{\boldsymbol{\pi}}_s$, $\tilde{A}_i$, $\tilde{B}_i$, $\boldsymbol{\Phi}_{i, nt}$, and reconstructed $\boldsymbol{\Phi}_i$ up to machine precision (`np.allclose(..., atol=1e-12)`).
3. **Learner (`src/learners/learnmaa2c_gt_learner.py`) & Config (`src/config/algs/`):**
   - Register `learnmaa2c_gt_learner` in `src/learners/__init__.py`.
   - Create config `learnmaa2c_gt.yaml` mirroring `drmaa2c_gt.yaml` with hyperparameters `gep_eps: 1.0e-6` and `gep_scale_tol: 1.0e-8`.
   - Ensure the shared critic (`centralV.py`) and target critic updates receive the per-agent shaped rewards `r_shaped` of shape `(batch_size, seq_len, n_agents)` seamlessly.

## Agreed clarifications and repository integration

These decisions supplement the specification above; they do not replace its equations.

- **Policy exactness and comparison:** Require `use_rnn=False` and `obs_last_action=False`. The existing `rnn` agent class becomes an MLP under this setting. Resetting recurrent hidden state at every enumerated state would not give the actual history-dependent rollout policy. All three StageGate comparison configs use this feedforward architecture.
- **Reward scale:** Require `standardise_rewards=False` in Learn and configure all three StageGate comparisons to use raw rewards. The cached reward column and shaped rewards use environment units, including the selected `sum`/`mean` scalarisation. Mean subtraction can change episodic preferences when actions affect episode length. Return standardisation remains inherited and is disabled in all three comparison configs.
- **Initial environment coverage:** Ship StageGate and a reusable full-enumeration wrapper for registered tabular models. The existing N-step matrix game and non-tabular environments require additional dynamics adapters; reward-oracle availability alone does not imply support.
- **Model hooks:** In addition to section 0.2, adapters supply full-state `state`, `obs`, and `avail_actions` tables through `get_policy_inputs()`, and `get_transition_probabilities(state_indices, joint_actions)` with shape `[K, S]`. This supports generic policy evaluation and full enumeration without environment branches in the learner. Full-state IDs index the input tables; transient columns use the explicit non-terminal ordering.
- **Action dimensions:** Follow BasicMAC's shared action-slot count. Agent-specific unavailable slots are masked; their enumerated rows have zero policy mass. Models still provide defined transition/reward queries for those slots, as they do for dummy inactive actions.
- **Ordering and memory:** Expose contiguous row slices, active-agent ordering, and effective action tuples. Contract state blocks directly into the GEP matrices, algebraically equal to global block-diagonal assembly. Refuse enumeration above `tabular_max_rows=4096` before materializing Cartesian products.
- **Occupancy:** Do not renormalize the transient occupancy to sum to one. The missing mass corresponds to the removed terminal state.
- **Episode boundaries and baseline parity (supersedes the original integration):** StageGate supplies `info["episode_limit"] = truncated` from its internal flag, so truncations store zero termination and goals, including goals exactly at the outer limit, store one. Learn uses DR's exact training mask and inherits the vanilla critic and n-step targets. PBRS uses exact model-expected successor potentials, including at truncation cutoffs, but cannot guarantee bootstrap cancellation where vanilla targets are incorrect: they may bootstrap true terminals and mishandle shorter truncations inside padded batches. The legacy mask can count a shorter truncation's final observation as a row; PBRS zero-fills rows lacking a filled successor without altering that training mask. These limitations are accepted for exact baseline parity. `add_value_last_step=True` is used in all comparisons.
- **Numerics:** Work in CPU float64; retain regularization and affine-scaling fallback. Apply the section 6 signal guard with `gep_signal_tol=1e-10`, recording acceptance/fallback reasons. Repeated resolved largest eigenvalues can still leave potentials nonunique; no tie-breaking, eigenvalue cutoff, potential clipping, or shift normalization is introduced. The small StageGate comparison in section 9 remains required for matrices, guard decisions, and accepted potentials.
- **Config source:** This repository has environment-specific Dr.MAA2C-GT configs rather than `drmaa2c_gt.yaml`. Base the new config on `drmaa2c_gt_stage_gate_mmdp.yaml`, applying the agreed feedforward and raw-reward settings.
- **Diagnostics:** Optional `gep_print_first_update=False` prints the full applied potential table once before the first nonempty update. Report per-agent traces, signal reference/threshold, raw eigenvalue and trailing component, selected-direction signal, relative GEP residual, fallback reason, and unshaped/applied-shaped quotients with both raw and regularized denominators. Unavailable/undefined values and zero-denominator infinities are explicit. A fallback's applied quotient is separate from its rejected eigenpair.

## Implementation traceability

| Specification | Implementation | Verification |
|---|---|---|
| 0–1: model, rows, transient columns, raw rewards | `src/utils/dynamics_adapters/` | Row counts, row guard, oracle call count, permuted state order |
| 2: exact occupancy | `LearnabilityPotentialSolver.compute_matrices` | Linear-system residual and reduced/full comparison |
| 3: all variance cases | `LearnabilityPotentialSolver.variance_blocks` | Direct nested expectations and reduced/full matrices |
| 4–5: cached operator and GEP matrices | `LearnabilityPotentialSolver` | Shapes, symmetry, exact block contractions |
| 6–7: per-agent solve and reconstruction | `LearnabilityPotentialSolver.solve` | GEP comparisons, terminal index, numerical fallbacks |
| 8: shaped rewards and critic targets | `LearnMAA2CGTLearner`, inherited `ActorCriticLearner` targets | PBRS telescoping, vanilla mask/target parity and retained boundary errors, training/reload |
| 9: integration | Registry and `learnmaa2c_gt_stage_gate_mmdp.yaml` | Restored runner checks, diagnostics, and matched CPU smoke runs |

Focused verification is in `tests/test_learnmaa2c_gt.py`.
