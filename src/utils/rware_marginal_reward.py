"""One-step marginal delivery rewards for individual-reward RWARE."""
import numpy as np
from rware.warehouse import Action, Direction, RewardType
from utils.neural_reward_oracles import evaluate_context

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
    # No motion into a standing shelf when carrying. The native simulator
    # permits following a robot carrying a shelf away from the target.
    starts,fronts,shelf_pos,requested,carried,carrying,carrying_request=(
        a[possible] for a in (starts,fronts,shelf_pos,requested,carried,carrying,carrying_request))
    shelf_ahead=(fronts[:,:,None]==shelf_pos[:,None,:]).any(-1)
    carrier_ahead=((fronts[:,:,None]==starts[:,None,:]) & carrying[:,None,:]).any(-1)
    fronts=np.where(carrying & shelf_ahead & ~carrier_ahead,starts,fronts)
    if n == 12:
        # Movement conflicts are resolved independently in disconnected grid
        # components. Include carriers at either goal (also unrequested shelves,
        # which can become a replacement request during this step).
        for b, state_id in enumerate(np.flatnonzero(possible)):
            start, front = starts[b], fronts[b]
            active = carrying[b] & (np.isin(start, goals) | np.isin(front, goals))
            linked = ((start[:, None] == front) | (front[:, None] == start)
                      | (front[:, None] == front))
            while True:
                expanded = active | linked[active].any(axis=0)
                if np.array_equal(expanded, active):
                    break
                active = expanded
            indices = np.flatnonzero(active & (front != start))
            k = len(indices)
            moves = ((np.arange(1 << k)[:, None] >> np.arange(k)) & 1).astype(bool)
            joint = np.zeros((len(moves), n), dtype=np.int64)
            joint[:, indices] = moves * Action.FORWARD.value
            rewards = np.array([evaluate_context(contexts[state_id], a, spec) for a in joint])
            probs = policies[state_id, indices, Action.FORWARD.value]
            weights = np.where(moves, probs, 1 - probs)
            out[state_id] = np.dot(rewards, weights.prod(axis=1))
            for j, agent in enumerate(indices):
                fixed = moves[:, j] == (actions[state_id, agent] == Action.FORWARD.value)
                teammates = weights[:, np.arange(k) != j].prod(axis=1)
                out[state_id, agent] = np.dot(rewards, fixed * teammates)
        return out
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
