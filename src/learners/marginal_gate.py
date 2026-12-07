"""Episode-level prequential checks for switching from team to marginal rewards."""
import torch


def episode_scores(team, marginal, baseline, valid):
    """Summarize fresh predictions, keeping all agents and timesteps in an episode together."""
    delta = marginal - baseline
    residual = team - marginal
    mask = valid.expand_as(delta)
    count = mask.sum((1, 2)).clamp_min(1)
    def average(values):
        return (values * mask).sum((1, 2)) / count
    improvement = average((team - baseline).square() - residual.square())
    columns = [improvement]
    for sign in (1, -1):
        group = (sign * delta > 0) & mask
        columns.extend((average(group * sign * delta), average(group * sign * residual),
                        group.any(dim=(1, 2)).double()))
    return torch.stack(columns, -1).detach().cpu()


def window_decision(scores, tolerance, min_episodes):
    """Require the episode-clustered approximate 95% interval to satisfy each margin."""
    def lower(values):
        return (values.mean() - 1.96 * values.std() / len(values)**.5).item()
    lower_gain = lower(scores[:, 0])
    metrics = {"mse_improvement": scores[:, 0].mean().item(), "mse_improvement_lower": lower_gain}
    passed = lower_gain > 0
    for label, offset in (("above", 1), ("below", 4)):
        gain, error, present = scores[:, offset:offset+3].T
        support = int(present.sum())
        margin = tolerance * gain
        bound = min(lower(margin - error), lower(margin + error))
        metrics.update({label+"_episodes": support, label+"_calibration_margin_lower": bound})
        if gain.sum() > 0:
            metrics[label+"_observed_over_predicted"] = ((gain+error).sum()/gain.sum()).item()
        passed = passed and support >= min_episodes and bound > 0
    return passed, metrics
