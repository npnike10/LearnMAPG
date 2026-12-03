"""Opt-in warmup action overrides; counts only real environment transitions."""
import torch as th

def warmup_actions(actions, availability, first_step, args, test_mode):
    flags = th.zeros(len(actions), dtype=th.uint8, device=actions.device)
    if test_mode or getattr(args, 'learner', '') != 'learnmaa2c_neural_gt_learner':
        return (actions, flags)
    flags = first_step + th.arange(len(actions), device=actions.device) < args.transition_warmup_steps
    if flags.any():
        actions = actions.clone()
        actions[flags] = th.distributions.Categorical(availability[flags].float()).sample()
    return (actions, flags.to(th.uint8))
