"""One-step marginal delivery rewards for individual-reward RWARE."""
import numpy as np
from rware.warehouse import Action, Direction, RewardType
from utils.neural_reward_oracles import evaluate_context


def _twelve_robot_reward_table(context, spec, moves, joint, starts, fronts, shelf_pos,
                              requested, carried, goals):
    """Resolve all forward/stay patterns, deferring tied paths to the full oracle."""
    n_patterns, n_agents = moves.shape
    carrying = carried >= 0
    standing_shelf = np.isin(fronts, shelf_pos) & ~np.isin(fronts, starts[carrying])
    fronts = np.where(carrying & standing_shelf, starts, fronts)

    # Each occupied cell points to its attempted destination. Empty destinations
    # point to themselves so a walk stays there once it reaches the end.
    cells = np.concatenate((starts, np.setdiff1d(fronts, starts)))
    ids = np.arange(n_agents)
    cell_index = {cell: index for index, cell in enumerate(cells)}
    targets = np.array([cell_index[cell] for cell in fronts])
    pattern = np.arange(n_patterns)[:, None]
    edges = np.broadcast_to(np.arange(len(cells)), (n_patterns, len(cells))).copy()
    edges[:, :n_agents] = np.where(moves, targets, ids)

    cursor = np.broadcast_to(ids, moves.shape)
    distance = np.zeros_like(cursor)
    on_cycle = np.zeros_like(moves)
    for step in range(1, n_agents + 1):
        distance += cursor < n_agents
        cursor = edges[pattern, cursor]
        if step >= 3:
            on_cycle |= cursor == ids
    # Stationary robots and two-robot swaps cannot move.
    next_cell = edges[:, :n_agents]
    on_cycle &= (next_cell != ids) & (edges[pattern, next_cell] != ids)

    moving = np.zeros_like(moves)
    tied = np.zeros(n_patterns, dtype=bool)
    for empty_cell in range(n_agents, len(cells)):
        lengths = np.where(cursor == empty_cell, distance, 0)
        longest = lengths.max(axis=1, keepdims=True)
        winners = (longest > 0) & (lengths == longest)
        tied |= winners.sum(axis=1) > 1
        moving |= winners
    for _ in range(n_agents - 1):
        rows, agents = np.nonzero(moving)
        downstream = edges[rows, agents]
        occupied = downstream < n_agents
        moving[rows[occupied], downstream[occupied]] = True
    moving |= on_cycle

    final = np.where(moving, cells[next_cell], starts)
    shelves = np.broadcast_to(shelf_pos, (n_patterns, len(shelf_pos))).copy()
    shelves[:, carried[carrying]] = final[:, carrying]
    first, second = (shelves == goal for goal in goals)
    first_delivery = (first & requested).any(axis=1)
    second_delivery = (second & requested).any(axis=1)
    table = first_delivery.astype(float) + second_delivery
    # A delivery at the first goal can request a shelf already at the second.
    replacement = first_delivery & ~second_delivery & second.any(axis=1)
    table += replacement / (len(requested) - requested.sum())
    for row in np.flatnonzero(tied):
        table[row] = evaluate_context(context, joint[row], spec)
    return table


def marginal_delivery_reward(contexts, actions, policies, spec):
    if spec['reward_type'] != RewardType.INDIVIDUAL.value or spec['agents'] not in (4, 12) or len(spec['goals']) != 2:
        raise ValueError('This calculation requires the individual-reward four- or twelve-agent, two-goal task.')
    cols,rows=spec['shape'][1],spec['shape'][0]
    n=spec['agents'];m=spec['shelves']
    shelves=contexts[:,:3*m].reshape(-1,m,3).astype(np.int64)
    agents=contexts[:,3*m:].reshape(-1,n,6).astype(np.int64)
    goals=np.asarray([x+y*cols for x,y in spec['goals']])
    starts=agents[...,0]+cols*agents[...,1]
    shelf_pos=shelves[...,0]+cols*shelves[...,1]
    requested=shelves[...,2].astype(bool)
    carried=agents[...,3]-1
    batch=np.arange(len(contexts))[:,None]
    carrying=carried>=0
    carrying_request=carrying & requested[batch,carried]
    dxy=np.empty((4,2),dtype=np.int64)
    for d,diff in [(Direction.UP,(0,-1)),(Direction.DOWN,(0,1)),(Direction.LEFT,(-1,0)),(Direction.RIGHT,(1,0))]:
        dxy[d.value]=diff
    front_xy=np.clip(agents[...,:2]+dxy[agents[...,2]],0,[cols-1,rows-1])
    fronts=front_xy[...,0]+cols*front_xy[...,1]
    possible=(((shelf_pos[...,None]==goals)&requested[...,None]).any(axis=(1,2)) |
              ((fronts[...,None]==goals)&carrying_request[...,None]).any(axis=(1,2)))
    out=np.zeros((len(contexts),n),dtype=np.float32)
    if not possible.any():return out
    if n == 12:
        # Non-forward actions keep the shelf in place for this reward type.
        # Every robot participates in the native collision graph for every pattern.
        agent_ids = np.arange(n)
        moves = ((np.arange(1 << n)[:, None] >> agent_ids) & 1).astype(bool)
        joint = moves.astype(np.int64) * Action.FORWARD.value
        for state_id in np.flatnonzero(possible):
            table = _twelve_robot_reward_table(
                contexts[state_id], spec, moves, joint, starts[state_id], fronts[state_id],
                shelf_pos[state_id], requested[state_id], carried[state_id], goals,
            )
            probs = policies[state_id, :, Action.FORWARD.value].astype(np.float64)
            weights = np.where(moves, probs, 1 - probs)
            for focal in agent_ids:
                fixed = moves[:, focal] == (actions[state_id, focal] == Action.FORWARD.value)
                teammate_mass = weights[:, agent_ids != focal].prod(axis=1)
                out[state_id, focal] = np.dot(table, fixed * teammate_mass)
        return out
    # No motion into a standing shelf when carrying. The native simulator
    # permits following a robot carrying a shelf away from the target.
    starts,fronts,shelf_pos,requested,carried,carrying,carrying_request=(
        a[possible] for a in (starts,fronts,shelf_pos,requested,carried,carrying,carrying_request))
    shelf_ahead=(fronts[:,:,None]==shelf_pos[:,None,:]).any(-1)
    carrier_ahead=((fronts[:,:,None]==starts[:,None,:]) & carrying[:,None,:]).any(-1)
    fronts=np.where(carrying & shelf_ahead & ~carrier_ahead,starts,fronts)
    moves=((np.arange(2**n)[:,None]>>np.arange(n))&1).astype(bool)
    dest=np.where(moves[None],fronts[:,None],starts[:,None])
    stationary=dest==starts[:,None]
    followers=dest[:,:,:,None]==starts[:,None,None,:]
    # A stationary robot blocks every chain of followers. A direct swap
    # also fails in RWARE. Longer obstacle-free cycles are permitted.
    swap=(followers & followers.swapaxes(-1,-2) & ~np.eye(n,dtype=bool)).any(-1)
    blocked=stationary|swap
    for _ in range(n):
        blocked |= (followers & blocked[:,:,None,:]).any(-1)
    final=np.where(blocked,starts[:,None,:],dest)
    # Moving contenders for one square can be resolved by a graph longest
    # path. Defer every such pattern to the repository's exact reward oracle.
    ambiguous=((final[:,:,:,None]==final[:,:,None,:]) & ~np.eye(n,dtype=bool)).any(axis=(-2,-1))
    # Move each carried shelf with its carrier; all other shelves stay put.
    shelf_final=np.broadcast_to(shelf_pos[:,None,:],(len(starts),len(moves),m)).copy()
    for i in range(n):
        b=np.flatnonzero(carrying[:,i])
        shelf_final[b,:,carried[b,i]]=final[b,:,i]
    at_goal=shelf_final[:,:,:,None]==goals
    deliver=(at_goal & requested[:,None,:,None]).any(2)
    second_unrequested=at_goal[:,:,:,1].any(2) & ~deliver[:,:,1]
    # A first delivery can make a shelf already on the second goal the
    # replacement request before the simulator checks the second goal.
    table=deliver.sum(-1)+(deliver[:,:,0]&second_unrequested)/(m-requested.sum(-1,keepdims=True))
    selected=np.flatnonzero(possible)
    for b,j in zip(*np.nonzero(ambiguous)):
        table[b,j]=evaluate_context(contexts[selected[b]],moves[j].astype(int)*Action.FORWARD.value,spec)
    p=policies[possible,:,Action.FORWARD.value]
    w=np.where(moves[None],p[:,None],1-p[:,None])
    executed=actions[possible]==Action.FORWARD.value
    for i in range(n):
        keep=moves[:,i]==executed[:,i,None]
        out[selected,i]=(table*keep*w[...,np.arange(n)!=i].prod(-1)).sum(-1)
    return out
