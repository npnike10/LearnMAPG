# LearnMAA2C-Neural-GT: objective, derivation, and approximations

The source of the objective is [the existing specification](LEARNMAA2C_GT_SPEC.md), sections 2–5, implemented by `LearnabilityPotentialSolver.variance_blocks` and `compute_matrices`. The sampling estimators below are new; the exact GEP is unchanged.

## Exact signal and noise

For a fixed policy, let the model-expected shaped reward for agent $i$ be

$$g_i(s,\mathbf a)=R(s,\mathbf a)+\gamma\mathbb E_{s'\mid s,\mathbf a}[\Phi_i(s')]-\Phi_i(s).$$

Terminal successor potentials are zero. Write $a,b$ for focal-agent actions and $u,v$ for other-agent joint actions. In the exact feed-forward case, policies are conditioned on the current observations corresponding to $s$; independent draws are indicated explicitly.

For recurrent D, each sampled timestep supplies a history context: use $\pi^i(a\mid\tau_t^i)$ and hold the histories and masks fixed across action resamplings. The outer average is over visited state/history contexts. The same variance identities and estimators apply context by context; different histories are not merged merely because their states match.

$$S_i(s)=\mathbb E_{u\sim\pi^{-i},\ a,b\overset{\mathrm{iid}}\sim\pi^i}
[(g_i(s,(a,u))-g_i(s,(b,u)))^2],$$

$$N_i(s)=\mathbb E_{a\sim\pi^i,\ u,v\overset{\mathrm{iid}}\sim\pi^{-i}}
[(g_i(s,(a,u))-g_i(s,(a,v)))^2].$$

The global totals are $\mathcal S_i=\sum_s d^\pi(s)S_i(s)$ and $\mathcal N_i=\sum_s d^\pi(s)N_i(s)$, with

$$d^\pi=(1-\gamma)(I-\gamma(P^\pi)^\top)^{-1}\rho_0.$$

This transient occupancy is not renormalized after removing terminals. In the exact implementation, for $x_i=[\Phi_{i,nt};1]$ and $\widetilde L=[\gamma P-E\mid r]$,

$$\mathcal S_i=x_i^\top\widetilde L^\top M_i\widetilde Lx_i=x_i^\top\widetilde A_ix_i,$$
$$\mathcal N_i=x_i^\top\widetilde L^\top M_{-i}\widetilde Lx_i=x_i^\top\widetilde B_ix_i.$$

Thus these are the same signal/noise quantities represented by the existing GEP matrices, rather than a new definition based on realized reward variance.

## Exact focal-action summation

For independent identically distributed $X,X'$, expanding the square gives

$$\mathbb E[(X-X')^2]=2\mathbb E[X^2]-2\mathbb E[X]^2=2\operatorname{Var}(X).$$

Consequently,

$$S_i(s)=2\mathbb E_{u\sim\pi^{-i}}[\operatorname{Var}_{a\sim\pi^i}g_i(s,(a,u))].$$

For each sampled state, independently draw $K$ pairs $u_k,v_k\sim\pi^{-i}$. Enumerate all available focal actions, with $p_a=\pi^i(a\mid s)$ and $z^u_{k,a}=\widehat g_i(s,(a,u_k))$ (similarly for $v$). Define the exact weighted population variance

$$V_p(z)=\sum_a p_a\left(z_a-\sum_b p_bz_b\right)^2.$$

The implemented estimators are

$$\widehat S_i(s)=\frac1K\sum_{k=1}^K[V_p(z^u_k)+V_p(z^v_k)],$$
$$\widehat N_i(s)=\frac1K\sum_{k=1}^K\sum_a p_a(z^u_{k,a}-z^v_{k,a})^2.$$

Taking expectations over the pairs proves equivalence to the definitions above. Both moments are unbiased for a fixed approximate successor evaluator. No Bessel correction is appropriate: focal-action probabilities are summed exactly. Other-agent actions are sampled in **both** moments. The implementation shares full joint-action draws across focal agents; this correlates their estimates without changing any marginal expectation.

The current-state term $-\Phi_i(s)$ cancels in every action difference and is omitted during objective evaluation. It is retained in actor reward shaping.

## Occupancy from ordinary rollouts

For $M$ fresh episodes and their valid pre-transition states,

$$\widehat{\mathcal F}=\frac{1-\gamma}{M}\sum_{e=1}^M\sum_{t<T_e}\gamma^t\widehat f(s_{e,t}).$$

There are $Q$ valid transitions. Uniformly sample $B=\min(Q,\texttt{potential\_state\_batch\_size})$ without replacement and compute

$$\widehat{\mathcal F}=\frac{Q(1-\gamma)}{MB}\sum_{b=1}^B\gamma^{t_b}\widehat f(s_b).$$

This subsampling is unbiased conditional on the finite episode batch. The numerator and denominator use this weighting separately. Neither occupancy nor time weights are normalized to sum to one; doing so would alter the scalar stabilizer's relative effect.

The batch must contain only the current collection: `batch_size_run == batch_size == buffer_size`. Final observation-only rows and padding are excluded; actual terminal transitions remain part of the potential objective. The transition FIFO is not the source of occupancy samples.

## Neural objective and derivatives

The shared network receives state and one-hot agent identity:

$$\Phi_\psi(s,i)=B_\Phi\tanh(h_\psi(s,i)/B_\Phi).$$

The learner minimizes the negative of

$$J(\psi)=\frac1n\sum_i\frac{\widehat{\mathcal S}_i(\psi)}{\widehat{\mathcal N}_i(\psi)+\epsilon_{\rm ratio}}.$$

This is a ratio of separately aggregated moments, **not** an average of statewise ratios. A ratio of unbiased estimates is generally biased, as is its finite-sample gradient. Parameter sharing couples agents' optimization.

For memory-bounded backward passes, first obtain total moments without autograd. Then freeze

$$\alpha_i=(\widehat{\mathcal N}_i+\epsilon)^{-1},\qquad
\beta_i=-\widehat{\mathcal S}_i(\widehat{\mathcal N}_i+\epsilon)^{-2}.$$

On the identical queries, accumulate chunk gradients of

$$-\frac1n\sum_i(\alpha_i\widehat{\mathcal S}_{i,c}+\beta_i\widehat{\mathcal N}_{i,c}).$$

Their sum equals the full sampled-ratio gradient. Update weights only after all chunks; resample states/actions between optimizer steps. Policies, rewards, termination indicators, and transition predictions are detached. Potential evaluations retain gradients to $\psi$.

The existing GEP instead optimizes

$$\mathcal S_i/(\mathcal N_i+\epsilon_{\rm GEP}\|x_i\|_2^2).$$

The scalar neural stabilizer is not that regularization. Exact-neural mode C uses exact GEP **moments**, but retains the neural stabilizer and bound, so it is not an identical-objective optimizer comparison.

## Transition approximation and actual actor rewards

Variant D predicts

$$\widehat s'=s+f_\xi(s,\mathbf a),\qquad
\widehat g_i=R(s,\mathbf a)+\gamma(1-D)\Phi_\psi(\widehat s',i)-\Phi_\psi(s,i).$$

The transition loss is the batch mean of squared **vector** L2 errors, not a mean over state coordinates:

$$\mathcal L_\xi=\frac1B\sum_b\|(s'_b-s_b)-f_\xi(s_b,\mathbf a_b)\|_2^2.$$

Only valid nonterminal successors train this model. Raw replay successors shape actor rewards:

$$r'_{t,i}=r_t+\gamma(1-\mathrm{terminated}_t)\Phi_\psi(s_{t+1},i)-\Phi_\psi(s_t,i).$$

These rewards are detached. No model-generated successor is substituted into actor/critic training.

## Accepted approximation boundaries and scaling

- Episode cutoffs omit occupancy tails. Their discounted mass is at most $\gamma^H$, before accounting for earlier termination; at $\gamma=.99,H=50$ this upper bound is about $.605$. More minibatch samples cannot restore an unobserved tail.
- Existing Gymma centralized states concatenate local observations. They can alias physical states; the transition network therefore approximates dynamics conditional on this representation. The ideal Markov-state derivation is not an exact characterization of these aliased inputs.
- Ground-truth reward contexts contain extra information, confined to the reward oracle. Empirical objectives average over contexts actually encountered in rollouts.
- RWARE request replacement is stochastic. Generally $\Phi(\mathbb E[s'])\ne\mathbb E[\Phi(s')]$. The deterministic delta model has approximation error beyond ordinary Monte Carlo error; no Taylor-error guarantee is claimed.
- Bounded shared neural potentials, finite optimizer steps, different regularization, and inherited critic/n-step boundary behavior prevent claims of GEP-equivalent optima.
- Logical counterfactual queries scale as approximately $2BK\sum_i A_i$, with extra physical evaluations for the second gradient pass. Query cost also grows with input dimensions; sampling coverage can deteriorate for rare coordinated actions.
- FIFO replay eventually evicts warmup transitions. Random warmup does not guarantee joint-action coverage.
- CPU reward-oracle evaluation can dominate runtime. No comparable wall-clock speed to MAA2C/MAPPO is claimed.
