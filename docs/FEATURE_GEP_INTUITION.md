# From tabular potentials to learned features

**1. What does the original GEP choose?** For a fixed policy, each agent $i$ gets one free potential value $\Phi_i(s)$ per nonterminal state. PBRS adds $\gamma\Phi_i(s')-\Phi_i(s)$ to the reward on a transition. To compute learnability, we use its expectation at each state and joint action:

$$g_i(s,a)=R(s,a)+\gamma\,\mathbb E[\Phi_i(s')\mid s,a]-\Phi_i(s).$$

Signal measures how much $g_i$ changes when only agent $i$ changes its action. Noise measures how much it changes when only the other agents change theirs. Both average **squared differences** over actions and visited states. Since $g_i$ is linear in the potential table plus a known reward, both averages are quadratic in $x_i=[\Phi_{i,\mathrm{nt}};1]$. The trailing 1 accounts for the reward. Their ratio gives the GEP.

**2. Where do features enter?** Choose a state encoder $z(s)\in\mathbb R^d$ and give each agent its own weights $w_i$. Wherever PBRS evaluates a potential, substitute

$$\Phi_i(s)=z(s)^\top w_i,\qquad z(\text{terminal})=0.$$

The reward oracle, policy inputs, action masks, and visitation weights still use their original inputs. For counterfactual actions we now need $\mathbb E[z(s')\mid s,a]$. D's existing delta predictor can approximate this by encoding its predicted successor, with terminal contributions zeroed. For actual actor rewards we encode the observed successor.

**3. How does the GEP change?** Let $Z$ have one feature row per nonterminal state. The table an agent can produce is now $Zw_i$. With $y_i=[w_i;1]$ and $T=\operatorname{diag}(Z,1)$, we have $x_i=Ty_i$. So if $A_i,B_i$ are the original signal and noise matrices, the feature matrices are simply

$$A_i^{z}=T^\top A_iT,\qquad B_i^{z}=T^\top B_iT.$$

One-hot state features give $Z=I$ and recover the original problem. With $d$ features the solve is only $(d+1)\times(d+1)$. In RWARE we can build these small matrices directly from sampled action differences, without constructing $Z$ for every state. For an exact comparison to A, its denominator ridge also projects: $\epsilon I$ becomes $\epsilon T^\top T$. Adding $\epsilon I$ directly in feature coordinates instead penalizes the size of the weights, so feature scaling matters.

**4. What should the encoder learn?** The GEP finds the best weights for a **fixed** set of features. The encoder determines **which potential tables are possible**. For example, a single feature equal to the StageGate index identifies every stage, yet every agent's potential must then be a straight line in that index. It cannot change sharply at one agent's gate and stay flat elsewhere.

The ideal criterion follows directly: **do the features let each agent achieve a high signal-to-noise ratio after solving for its weights?** For a first experiment, train $z(s)$ by giving a decoder $z(s)$ and the joint action and asking it to predict the observed state change. This is a practical proxy: it encourages the encoder to distinguish states where actions have different effects. Its prediction error alone cannot tell us whether those distinctions are useful to a *linear* potential. StageGate gives us a direct check: freeze the policy and encoder, solve the feature GEP with exact expectations, and compare each agent's achieved ratio with the tabular optimum under the same regularization.

### Using the sampled learner

The RWARE and StageGate feature-GEP configs use `potential_architecture=raw_state` by default. Each update fits one linear potential per agent on the current rollout batch. The optional `predictive_encoder` basis learns features by predicting state changes. The actor receives shaping computed from observed successors.

| Setting | Default | Effect |
|---|---:|---|
| `gep_eps` | `1e-6` | Adds `gep_eps * (1 + ‖w‖²)` to the denominator. Larger values penalize large coefficients. |
| `gep_shaping_rms_cap` | `0` | A positive value bounds each agent’s shaping RMS on the fitting batch. |
| `gep_reward_stratified` | `false` | Reserves sampled contexts for nonzero observed rewards and corrects the moment weights for inclusion probability. |
| `gep_apply_shaping` | `true` | Set to false for a raw-reward control with the same potential fitting procedure. |

On RWARE Tiny 4-agent, a cap of 0.1 improved on cap 1 in a matched 2M-step pilot. With cap 0.1, increasing the ridge to 0.001 reduced offline successor-potential prediction errors. Neither setting established a task-return advantage over MAA2C. Treat those values as experiment settings. Monitor raw test return, per-agent shaping RMS and `gep_fallback_agents` (the number of agents assigned zero potential at an update).
