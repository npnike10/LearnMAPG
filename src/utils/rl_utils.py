import torch as th


def build_td_lambda_targets(rewards, terminated, mask, target_qs, n_agents, gamma, td_lambda):
    # Assumes  <target_qs > in B*T*A and <reward >, <terminated >, <mask > in (at least) B*T-1*1
    # Initialise  last  lambda -return  for  not  terminated  episodes
    ret = target_qs.new_zeros(*target_qs.shape)
    ret[:, -1] = target_qs[:, -1] * (1 - th.sum(terminated, dim=1))
    # Backwards  recursive  update  of the "forward  view"
    for t in range(ret.shape[1] - 2, -1,  -1):
        ret[:, t] = td_lambda * gamma * ret[:, t + 1] + mask[:, t] \
                    * (rewards[:, t] + (1 - td_lambda) * gamma * target_qs[:, t + 1] * (1 - terminated[:, t]))
    # Returns lambda-return from t=0 to t=T-1, i.e. in B*T-1*A
    return ret[:, 0:-1]


def discount_rewards(rewards, terminated, mask, n_agents, gamma):
    # Assumes  <reward >, <terminated > in (at least) B*T-1*1
    # Initialise  last  return  for  not  terminated  episodes
    ret = rewards.new_zeros(*rewards.shape)
    ret[:, -1] = rewards[:, -1] * mask[:, -1]
    # Backwards  recursive  update  of the "forward  view"
    for t in range(ret.shape[1] - 2, -1,  -1):
        ret[:, t] = mask[:, t] * rewards[:, t] + gamma * ret[:, t + 1] * (1 - terminated[:, t])
    # Returns discounted rewards from t=0 to t=T-1, i.e. in B*T-1*A
    return ret


def build_masks(batch):
    """Build the masks over the transitions of an episode batch.

    Returns two float tensors of shape (batch_size, T, 1), with T the number of
    transitions (`batch.max_seq_length - 1`):

    - `valid_mask[:, t]` is 1 if step t is a transition of its episode. The
      runners write the final observation of an episode into the slot after its
      last transition and mark that slot as filled, so a transition at t is a
      filled slot that is followed by another filled slot.
    - `bootstrap_mask[:, t]` is 1 if step t is valid and the episode did not
      terminate at t, so the value of the state at t + 1 should be bootstrapped
      from. Time-limit truncations are not terminations, so the last transition
      of a truncated episode keeps its bootstrap.

    Example: an episode with 3 transitions in a batch with 5 transition slots
    (slot 5, the last state of the longest episode, is not a transition).

        slot t                    0     1     2     3      4
        content                 step  step  step  final  padding
                                                  obs
        filled[t]                 1     1     1     1      0
        filled[t + 1]             1     1     1     0      0
        valid_mask[t]             1     1     1     0      0
        if the episode terminated at t=2:
        terminated[t]             0     0     1     0      0
        bootstrap_mask[t]         1     1     0     0      0
        if it was truncated at t=2 instead:
        terminated[t]             0     0     0     0      0
        bootstrap_mask[t]         1     1     1     0      0
    """
    filled = batch["filled"].float()
    valid_mask = filled[:, :-1] * filled[:, 1:]
    terminated = batch["terminated"][:, :-1].float()
    bootstrap_mask = valid_mask * (1 - terminated)
    return valid_mask, bootstrap_mask


class NStepReturnsMixin:
    """Shared n-step targets for EPyMARL's state-value and action-value critics."""

    def nstep_returns(self, rewards, mask, bootstrap_mask, values, nsteps):
        """Use each episode's actual successor, including at a collection cutoff.

        EPyMARL stores one episode per row, with T transition slots and T+1
        observations. The final observation has a value but no outgoing reward.
        Masks may be shared by all agents (COMA) or expanded per agent.
        """
        valid = mask.bool()
        if nsteps == 0:
            return th.where(valid, values[:, :-1], 0.0)

        next_valid = th.cat((valid[:, 1:], th.zeros_like(valid[:, :1])), dim=1)
        rewards = th.where(valid, rewards, 0.0)
        # The last reward counts even when its successor is terminal.
        bootstrap = bootstrap_mask.bool()
        if not self.args.add_value_last_step:
            bootstrap = bootstrap & next_valid
        next_values = th.where(bootstrap, values[:, 1:], 0.0)
        cutoff_values = th.where(next_valid, 0.0, next_values)

        # Sum each offset for all starting times together. Before the n-step
        # horizon only a cutoff bootstraps. At the horizon any live state does.
        targets = th.zeros_like(values[:, :-1])
        length = rewards.size(1)
        for offset in range(min(nsteps, length)):
            window = targets[:, :length - offset]
            window += self.args.gamma**offset * rewards[:, offset:]
            successor = next_values if offset + 1 == nsteps else cutoff_values
            window += self.args.gamma ** (offset + 1) * successor[:, offset:]
        return targets
