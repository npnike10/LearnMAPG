"""Reward-only adapters. Native movement/loading rules mirror lbforaging/rware 2.0.0.
No environment step/reset, stochastic draws, or successor outputs are exposed.
Sources: github.com/semitable/robotic-warehouse and github.com/semitable/lb-foraging.

MIT License

Copyright (c) 2021 Filippos Christianos

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.

"""
from collections import defaultdict
from types import SimpleNamespace, MethodType
import numpy as np
import torch as th

class PlayerKey:

    def __init__(self, row):
        self.position = tuple(map(int, row[:2]))
        self.level = int(row[2])
        self.key = int(row[3])
        self.reward = 0.0

    def __hash__(self):
        return self.key

def lbf_reward(self, actions):
    from lbforaging.foraging.environment import Action
    actions = [Action(a) if Action(a) in self._valid_actions[p] else Action.NONE for p, a in zip(self.players, actions)]
    for i, (player, action) in enumerate(zip(self.players, actions)):
        if action not in self._valid_actions[player]:
            self.logger.info('{}{} attempted invalid action {}.'.format(player.name, player.position, action))
            actions[i] = Action.NONE
    loading_players = set()
    collisions = defaultdict(list)
    for player, action in zip(self.players, actions):
        if action == Action.NONE:
            collisions[player.position].append(player)
        elif action == Action.NORTH:
            collisions[player.position[0] - 1, player.position[1]].append(player)
        elif action == Action.SOUTH:
            collisions[player.position[0] + 1, player.position[1]].append(player)
        elif action == Action.WEST:
            collisions[player.position[0], player.position[1] - 1].append(player)
        elif action == Action.EAST:
            collisions[player.position[0], player.position[1] + 1].append(player)
        elif action == Action.LOAD:
            collisions[player.position].append(player)
            loading_players.add(player)
    for k, v in collisions.items():
        if len(v) > 1:
            continue
        v[0].position = k
    while loading_players:
        player = loading_players.pop()
        frow, fcol = self.adjacent_food_location(*player.position)
        food = self.field[frow, fcol]
        adj_players = self.adjacent_players(frow, fcol)
        adj_players = [p for p in adj_players if p in loading_players or p is player]
        adj_player_level = sum([a.level for a in adj_players])
        loading_players = loading_players - set(adj_players)
        if adj_player_level < food:
            for a in adj_players:
                a.reward -= self.penalty
            continue
        for a in adj_players:
            a.reward = float(a.level * food)
            if self._normalize_reward:
                a.reward = a.reward / float(adj_player_level * self._food_spawned)
        self.field[frow, fcol] = 0
    return sum((p.reward for p in self.players))

def rware_reward(self, actions):
    import networkx as nx
    from rware.warehouse import Action, RewardType
    _LAYER_AGENTS, _LAYER_SHELFS = (0, 1)
    for agent, action in zip(self.agents, actions):
        if self.msg_bits > 0:
            agent.req_action = Action(action[0])
            agent.message[:] = action[1:]
        else:
            agent.req_action = Action(action)
    commited_agents = set()
    G = nx.DiGraph()
    for agent in self.agents:
        start = (agent.x, agent.y)
        target = agent.req_location(self.grid_size)
        if agent.carrying_shelf and start != target and self.grid[_LAYER_SHELFS, target[1], target[0]] and (not (self.grid[_LAYER_AGENTS, target[1], target[0]] and self.agents[self.grid[_LAYER_AGENTS, target[1], target[0]] - 1].carrying_shelf)):
            agent.req_action = Action.NOOP
            G.add_edge(start, start)
        else:
            G.add_edge(start, target)
    wcomps = [G.subgraph(c).copy() for c in nx.weakly_connected_components(G)]
    for comp in wcomps:
        try:
            cycle = nx.algorithms.find_cycle(comp)
            if len(cycle) == 2:
                continue
            for edge in cycle:
                start_node = edge[0]
                agent_id = self.grid[_LAYER_AGENTS, start_node[1], start_node[0]]
                if agent_id > 0:
                    commited_agents.add(agent_id)
        except nx.NetworkXNoCycle:
            longest_path = nx.algorithms.dag_longest_path(comp)
            for x, y in longest_path:
                agent_id = self.grid[_LAYER_AGENTS, y, x]
                if agent_id:
                    commited_agents.add(agent_id)
    commited_agents = set([self.agents[id_ - 1] for id_ in commited_agents])
    failed_agents = set(self.agents) - commited_agents
    for agent in failed_agents:
        assert agent.req_action == Action.FORWARD
        agent.req_action = Action.NOOP
    rewards = np.zeros(self.n_agents)
    for agent in self.agents:
        agent.prev_x, agent.prev_y = (agent.x, agent.y)
        if agent.req_action == Action.FORWARD:
            agent.x, agent.y = agent.req_location(self.grid_size)
            if agent.carrying_shelf:
                agent.carrying_shelf.x, agent.carrying_shelf.y = (agent.x, agent.y)
        elif agent.req_action in [Action.LEFT, Action.RIGHT]:
            agent.dir = agent.req_direction()
        elif agent.req_action == Action.TOGGLE_LOAD and (not agent.carrying_shelf):
            shelf_id = self.grid[_LAYER_SHELFS, agent.y, agent.x]
            if shelf_id:
                agent.carrying_shelf = self.shelfs[shelf_id - 1]
        elif agent.req_action == Action.TOGGLE_LOAD and agent.carrying_shelf:
            if not self._is_highway(agent.x, agent.y):
                agent.carrying_shelf = None
                if agent.has_delivered and self.reward_type == RewardType.TWO_STAGE:
                    rewards[agent.id - 1] += 0.5
                agent.has_delivered = False
    self._recalc_grid()
    requested = {s.id for s in self.request_queue}
    delivery = []
    for x, y in self.goals:
        sid = int(self.grid[1, y, x])
        delivery.append((sid, sid in requested if sid else False))
    expected = float(delivery[0][1]) + float(delivery[1][1])
    if delivery[0][1] and delivery[1][0] and (not delivery[1][1]):
        expected += 1.0 / (len(self.shelfs) - len(requested))
    scale = self.n_agents if self.reward_type == RewardType.GLOBAL else 0.5 if self.reward_type == RewardType.TWO_STAGE else 1.0
    return float(rewards.sum()) + scale * expected

def context_spec(env):
    if hasattr(env, 'field'):
        if not env._normalize_reward or env.penalty != 0:
            raise ValueError('Neural GT requires normalized zero-penalty LBF')
        return dict(kind='lbf', shape=tuple(env.field.shape), agents=len(env.players), length=env.field.size + 4 * len(env.players) + 1)
    if hasattr(env, 'highways'):
        if env.msg_bits or env.max_inactivity_steps or len(env.goals) != 2:
            raise ValueError('Neural GT requires standard two-goal RWARE without inactivity limits/messages')
        return dict(kind='rware', shape=tuple(env.grid_size), agents=env.n_agents, shelves=int((env.highways == 0).sum()), goals=env.goals, highways=env.highways.tolist(), reward_type=env.reward_type.value, length=3 * int((env.highways == 0).sum()) + 6 * env.n_agents)
    return None

def capture_context(env, spec):
    if spec['kind'] == 'lbf':
        return np.concatenate((env.field.ravel(), np.array([[*p.position, p.level, hash(p)] for p in env.players]).ravel(), [env._food_spawned])).astype(np.float64)
    requested = {s.id for s in env.request_queue}
    return np.concatenate((np.array([[s.x, s.y, s.id in requested] for s in env.shelfs]).ravel(), np.array([[a.x, a.y, a.dir.value, a.carrying_shelf.id if a.carrying_shelf else 0, a.has_delivered, a.id] for a in env.agents]).ravel())).astype(np.float64)

def evaluate_context(context, actions, spec):
    if spec['kind'] == 'lbf':
        from lbforaging.foraging.environment import ForagingEnv, Action
        d = int(np.prod(spec['shape']))
        n = spec['agents']
        env = SimpleNamespace(field=context[:d].reshape(spec['shape']).astype(int).copy(), rows=spec['shape'][0], cols=spec['shape'][1], penalty=0.0, _normalize_reward=True, _food_spawned=context[-1], players=[PlayerKey(r) for r in context[d:d + 4 * n].reshape(n, 4)])
        for name in ('adjacent_food', 'adjacent_food_location', 'adjacent_players', '_is_valid_action'):
            setattr(env, name, MethodType(getattr(ForagingEnv, name), env))
        env._valid_actions = {p: [a for a in Action if env._is_valid_action(p, a)] for p in env.players}
        return lbf_reward(env, actions)
    from rware.warehouse import Agent, Direction, RewardType
    m, n = (spec['shelves'], spec['agents'])
    shelves = [SimpleNamespace(id=i + 1, x=int(r[0]), y=int(r[1])) for i, r in enumerate(context[:3 * m].reshape(m, 3))]
    agents = []
    for row in context[3 * m:].reshape(n, 6):
        a = object.__new__(Agent)
        a.x, a.y, a.dir = (int(row[0]), int(row[1]), Direction(int(row[2])))
        a.carrying_shelf = shelves[int(row[3]) - 1] if row[3] else None
        a.has_delivered, a.id = (bool(row[4]), int(row[5]))
        agents.append(a)
    env = SimpleNamespace(agents=agents, shelfs=shelves, msg_bits=0, grid_size=spec['shape'], n_agents=n, reward_type=RewardType(spec['reward_type']), goals=spec['goals'], request_queue=[s for s, r in zip(shelves, context[:3 * m].reshape(m, 3)) if r[2]])
    env._is_highway = lambda x, y: bool(spec['highways'][y][x])

    def recalc():
        env.grid = np.zeros((2, *spec['shape']), dtype=int)
        for a in agents:
            env.grid[0, a.y, a.x] = a.id
        for s in shelves:
            env.grid[1, s.y, s.x] = s.id
    env._recalc_grid = recalc
    recalc()
    return rware_reward(env, actions)

class ContextRewardOracle:
    requires_context = True

    def __init__(self, args):
        self.spec = args.reward_oracle_spec
        self.mean = args.reward_scalarisation == 'mean'

    def evaluate(self, states, actions, context):
        values = [evaluate_context(c, a, self.spec) for c, a in zip(context.detach().cpu().numpy(), actions.detach().cpu().numpy())]
        result = states.new_tensor(values)
        return result / self.spec['agents'] if self.mean else result
