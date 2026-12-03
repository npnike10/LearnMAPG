from collections import defaultdict

import numpy as np


ACTION_NONE = 0
ACTION_NORTH = 1
ACTION_SOUTH = 2
ACTION_WEST = 3
ACTION_EAST = 4
ACTION_LOAD = 5


def calculate_exact_lbf_reward(
    agent_positions,
    agent_levels,
    field,
    joint_action,
    penalty=0.0,
    normalize_reward=True,
    food_spawned=1.0,
):
    """
    Reproduces lbforaging ForagingEnv.step reward dynamics for one state-action pair.
    """
    n_agents = len(agent_positions)
    rewards = [0.0] * n_agents
    rows, cols = field.shape

    field_after_moves = np.array(field, copy=True)
    positions = [tuple(map(int, p)) for p in agent_positions]
    levels = [int(lvl) for lvl in agent_levels]
    actions = [int(a) for a in joint_action]

    def adjacent_food(local_field, row, col):
        return (
            local_field[max(row - 1, 0), col]
            + local_field[min(row + 1, rows - 1), col]
            + local_field[row, max(col - 1, 0)]
            + local_field[row, min(col + 1, cols - 1)]
        )

    def is_valid_action(action, row, col):
        if action == ACTION_NONE:
            return True
        if action == ACTION_NORTH:
            return row > 0 and field_after_moves[row - 1, col] == 0
        if action == ACTION_SOUTH:
            return row < rows - 1 and field_after_moves[row + 1, col] == 0
        if action == ACTION_WEST:
            return col > 0 and field_after_moves[row, col - 1] == 0
        if action == ACTION_EAST:
            return col < cols - 1 and field_after_moves[row, col + 1] == 0
        if action == ACTION_LOAD:
            return adjacent_food(field_after_moves, row, col) > 0
        return False

    filtered_actions = []
    for idx, action in enumerate(actions):
        prow, pcol = positions[idx]
        filtered_actions.append(action if is_valid_action(action, prow, pcol) else ACTION_NONE)

    collisions = defaultdict(list)
    loading_players = set()
    for idx, action in enumerate(filtered_actions):
        prow, pcol = positions[idx]
        if action == ACTION_NONE:
            target = (prow, pcol)
        elif action == ACTION_NORTH:
            target = (prow - 1, pcol)
        elif action == ACTION_SOUTH:
            target = (prow + 1, pcol)
        elif action == ACTION_WEST:
            target = (prow, pcol - 1)
        elif action == ACTION_EAST:
            target = (prow, pcol + 1)
        else:
            target = (prow, pcol)
            loading_players.add(idx)
        collisions[target].append(idx)

    for target, idxs in collisions.items():
        if len(idxs) == 1:
            positions[idxs[0]] = target

    def adjacent_food_location(local_field, row, col):
        if row > 1 and local_field[row - 1, col] > 0:
            return row - 1, col
        if row < rows - 1 and local_field[row + 1, col] > 0:
            return row + 1, col
        if col > 1 and local_field[row, col - 1] > 0:
            return row, col - 1
        if col < cols - 1 and local_field[row, col + 1] > 0:
            return row, col + 1
        return None

    def adjacent_players(row, col):
        adj = []
        for idx, (prow, pcol) in enumerate(positions):
            if (abs(prow - row) == 1 and pcol == col) or (
                abs(pcol - col) == 1 and prow == row
            ):
                adj.append(idx)
        return adj

    while loading_players:
        player_idx = loading_players.pop()
        prow, pcol = positions[player_idx]
        food_loc = adjacent_food_location(field_after_moves, prow, pcol)
        if food_loc is None:
            continue
        frow, fcol = food_loc
        food_level = int(field_after_moves[frow, fcol])

        adj_players = adjacent_players(frow, fcol)
        adj_players = [
            idx for idx in adj_players if (idx in loading_players) or (idx == player_idx)
        ]

        total_adj_level = sum(levels[idx] for idx in adj_players)
        loading_players = loading_players - set(adj_players)

        if total_adj_level < food_level:
            for idx in adj_players:
                rewards[idx] -= penalty
            continue

        for idx in adj_players:
            reward = float(levels[idx] * food_level)
            if normalize_reward:
                reward = reward / float(max(total_adj_level * food_spawned, 1e-12))
            rewards[idx] = reward
        field_after_moves[frow, fcol] = 0

    return rewards


def calculate_exact_lbf_common_reward_batch(
    field_flat,
    field_shape,
    agent_positions,
    agent_levels,
    joint_actions,
    food_spawned,
    penalty=0.0,
    normalize_reward=True,
):
    """
    Batched torch implementation of LBF reward dynamics.
    Inputs are torch tensors with matching leading dimensions.
    """
    import torch as th

    with th.no_grad():
        actions = joint_actions
        if actions.shape[-1] == 1:
            actions = actions.squeeze(-1)

        leading_shape = tuple(actions.shape[:-1])
        n_agents = actions.shape[-1]
        flat_count = int(np.prod(leading_shape)) if leading_shape else 1
        rows, cols = int(field_shape[0]), int(field_shape[1])

        device = actions.device

        actions = actions.detach().reshape(flat_count, n_agents).to(th.long)
        field = field_flat.detach().reshape(flat_count, rows, cols).to(th.long).clone()
        positions = (
            agent_positions.detach().reshape(flat_count, n_agents, 2).to(th.long).clone()
        )
        levels = agent_levels.detach().reshape(flat_count, n_agents).to(th.float32)
        spawned = food_spawned.detach().reshape(flat_count).to(th.float32)
        rewards = th.zeros((flat_count, n_agents), device=device, dtype=th.float32)

        # ---- valid action filtering (matches _is_valid_action) ----
        row = positions[..., 0]
        col = positions[..., 1]
        b_idx = th.arange(flat_count, device=device).unsqueeze(1).expand(-1, n_agents)

        adj_food = (
            field[b_idx, (row - 1).clamp(min=0), col]
            + field[b_idx, (row + 1).clamp(max=rows - 1), col]
            + field[b_idx, row, (col - 1).clamp(min=0)]
            + field[b_idx, row, (col + 1).clamp(max=cols - 1)]
        )

        north_cell = field[b_idx, (row - 1).clamp(min=0), col]
        south_cell = field[b_idx, (row + 1).clamp(max=rows - 1), col]
        west_cell = field[b_idx, row, (col - 1).clamp(min=0)]
        east_cell = field[b_idx, row, (col + 1).clamp(max=cols - 1)]

        can_none = actions == ACTION_NONE
        can_north = (actions == ACTION_NORTH) & (row > 0) & (north_cell == 0)
        can_south = (actions == ACTION_SOUTH) & (row < rows - 1) & (south_cell == 0)
        can_west = (actions == ACTION_WEST) & (col > 0) & (west_cell == 0)
        can_east = (actions == ACTION_EAST) & (col < cols - 1) & (east_cell == 0)
        can_load = (actions == ACTION_LOAD) & (adj_food > 0)
        valid = can_none | can_north | can_south | can_west | can_east | can_load
        filtered_actions = th.where(
            valid, actions, th.zeros_like(actions, device=device, dtype=actions.dtype)
        )

        # ---- movement with collision handling ----
        target_row = row.clone()
        target_col = col.clone()
        target_row = th.where(filtered_actions == ACTION_NORTH, row - 1, target_row)
        target_row = th.where(filtered_actions == ACTION_SOUTH, row + 1, target_row)
        target_col = th.where(filtered_actions == ACTION_WEST, col - 1, target_col)
        target_col = th.where(filtered_actions == ACTION_EAST, col + 1, target_col)

        target_hash = target_row * cols + target_col
        same_target = target_hash.unsqueeze(2) == target_hash.unsqueeze(1)
        collision_count = same_target.sum(dim=2)
        move_mask = collision_count == 1
        positions[..., 0] = th.where(move_mask, target_row, row)
        positions[..., 1] = th.where(move_mask, target_col, col)

        # ---- load resolution ----
        loading_mask = filtered_actions == ACTION_LOAD
        batch_ids = th.arange(flat_count, device=device)

        # At most n_agents disjoint groups can be processed per batch item.
        for _ in range(n_agents):
            has_loading = loading_mask.any(dim=1)
            if not has_loading.any():
                break

            # pop one loading player per batch item (first True index)
            selected_idx = loading_mask.long().argmax(dim=1)
            selected_mask = th.zeros_like(loading_mask)
            selected_mask[batch_ids, selected_idx] = has_loading

            loading_after_pop = loading_mask.clone()
            loading_after_pop[selected_mask] = False

            sel_row = positions[batch_ids, selected_idx, 0]
            sel_col = positions[batch_ids, selected_idx, 1]

            north_food = field[batch_ids, (sel_row - 1).clamp(min=0), sel_col]
            south_food = field[batch_ids, (sel_row + 1).clamp(max=rows - 1), sel_col]
            west_food = field[batch_ids, sel_row, (sel_col - 1).clamp(min=0)]
            east_food = field[batch_ids, sel_row, (sel_col + 1).clamp(max=cols - 1)]
            north_ok = (sel_row > 1) & (north_food > 0)
            south_ok = (sel_row < rows - 1) & (south_food > 0)
            west_ok = (sel_col > 1) & (west_food > 0)
            east_ok = (sel_col < cols - 1) & (east_food > 0)

            has_food_loc = north_ok | south_ok | west_ok | east_ok
            frow = th.where(north_ok, sel_row - 1, sel_row)
            fcol = th.where(north_ok, sel_col, sel_col)
            frow = th.where((~north_ok) & south_ok, sel_row + 1, frow)
            fcol = th.where((~north_ok) & south_ok, sel_col, fcol)
            frow = th.where((~north_ok) & (~south_ok) & west_ok, sel_row, frow)
            fcol = th.where((~north_ok) & (~south_ok) & west_ok, sel_col - 1, fcol)
            frow = th.where((~north_ok) & (~south_ok) & (~west_ok) & east_ok, sel_row, frow)
            fcol = th.where((~north_ok) & (~south_ok) & (~west_ok) & east_ok, sel_col + 1, fcol)

            food_val = th.where(
                has_food_loc,
                field[batch_ids, frow.clamp(0, rows - 1), fcol.clamp(0, cols - 1)],
                th.zeros(flat_count, device=device, dtype=field.dtype),
            ).to(th.float32)

            agent_row = positions[..., 0]
            agent_col = positions[..., 1]
            adj_mask = (
                ((agent_row - frow.unsqueeze(1)).abs() == 1) & (agent_col == fcol.unsqueeze(1))
            ) | (
                ((agent_col - fcol.unsqueeze(1)).abs() == 1) & (agent_row == frow.unsqueeze(1))
            )
            candidate_mask = loading_after_pop | selected_mask
            adj_mask = adj_mask & candidate_mask & has_food_loc.unsqueeze(1)

            adj_level = (levels * adj_mask.to(th.float32)).sum(dim=1)
            success = has_food_loc & (adj_level >= food_val)
            fail = has_food_loc & (~success)

            if penalty != 0.0:
                rewards = rewards - adj_mask.to(th.float32) * fail.unsqueeze(1).to(
                    th.float32
                ) * float(penalty)

            if normalize_reward:
                denom = (adj_level * spawned).clamp_min(1e-12)
                load_reward = levels * food_val.unsqueeze(1) / denom.unsqueeze(1)
            else:
                load_reward = levels * food_val.unsqueeze(1)

            success_agent_mask = adj_mask & success.unsqueeze(1)
            rewards = th.where(success_agent_mask, load_reward, rewards)

            if success.any():
                success_idx = success.nonzero(as_tuple=False).squeeze(-1)
                field[
                    success_idx,
                    frow[success_idx].clamp(0, rows - 1),
                    fcol[success_idx].clamp(0, cols - 1),
                ] = 0

            # remove grouped players from loading set
            loading_mask = loading_after_pop & (~adj_mask)

        team_reward = rewards.sum(dim=1).reshape(*leading_shape, 1)
        return team_reward.to(device=device, dtype=th.float32)
