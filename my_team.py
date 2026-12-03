# my_team.py
# Licensing Information: Please do not distribute or publish solutions to this
# project. You are free to use and extend these projects for educational
# purposes. The Pacman AI projects were developed at UC Berkeley, primarily by
# John DeNero (denero@cs.berkeley.edu) and Dan Klein (klein@cs.berkeley.edu).
# For more info, see http://inst.eecs.berkeley.edu/~cs188/sp09/pacman.html

import random
import sys
from collections import Counter, deque

import contest.util as util
from contest.capture_agents import CaptureAgent
from contest.game import Actions, Directions
from contest.util import nearest_point


# Team creation

def create_team(first_index, second_index, is_red,
                first='OffensiveTacticalAgent', second='DefensiveTacticalAgent', num_training=0):
    """
    Returns a team of two tactical agents.
    Creates a dedicated SharedTeamState per team instance to completely eliminate
    any crosstalk or color/territory confusion between teams or across matches.
    """
    shared = SharedTeamState(is_red)
    return [
        eval(first)(first_index, shared_state=shared),
        eval(second)(second_index, shared_state=shared)
    ]


# Backward compatibility aliases
OffensiveReflexAgent = None
DefensiveReflexAgent = None


# Shared Team State

class SharedTeamState:
    """
    Shared blackboard for a team instance. Holds precomputed map topology,
    corridor entrance clustering (top, mid, bot), exact Bayesian belief tracking,
    food loss events, enemy invasion statistics, and opponent profiling.
    """
    def __init__(self, is_red):
        self.is_red = is_red
        self.initialized = False
        self.width = 0
        self.height = 0
        self.walls = None
        self.legal_positions = []
        self.legal_neighbors = {}

        # Boundaries
        self.home_border_x = 0
        self.enemy_border_x = 0
        self.home_boundaries = []
        self.enemy_boundaries = []

        # 3 Strategic Corridors: 'top', 'mid', 'bot'
        self.corridors = {'top': [], 'mid': [], 'bot': []}
        self.corridor_ambush_points = {'top': None, 'mid': None, 'bot': None}
        self.zone_thresholds = (5.5, 10.5)

        # Dead ends: pos -> (junction_pos, depth)
        self.dead_ends = {}

        # Belief tracking: opponent_index -> Counter of position probabilities
        self.beliefs = {}
        self.last_seen_pos = {}
        self.last_food_defending = None
        self.food_eaten_positions = deque(maxlen=5)

        # Entrance corridors and invasion tendency tracking
        self.entrance_stats = Counter()

        # Opponent behavioral profiling
        self.opp_turns_as_pacman = Counter()
        self.opp_total_turns = Counter()
        self.opp_food_eaten = Counter()

    def setup(self, game_state, is_red, distancer):
        self.is_red = is_red
        if self.initialized:
            return

        self.walls = game_state.get_walls()
        self.width = self.walls.width
        self.height = self.walls.height

        # Legal positions and adjacency
        self.legal_positions = [
            (x, y) for x in range(self.width)
            for y in range(self.height)
            if not self.walls[x][y]
        ]
        self.legal_neighbors = {}
        for pos in self.legal_positions:
            x, y = pos
            nbrs = []
            for dx, dy in [(0, 1), (0, -1), (1, 0), (-1, 0)]:
                nx, ny = x + dx, y + dy
                if 0 <= nx < self.width and 0 <= ny < self.height and not self.walls[nx][ny]:
                    nbrs.append((nx, ny))
            self.legal_neighbors[pos] = nbrs

        # Boundaries:
        # Red side: x < mid_x (0 to mid_x - 1). Red border is mid_x - 1.
        # Blue side: x >= mid_x (mid_x to width - 1). Blue border is mid_x.
        mid_x = self.width // 2
        if self.is_red:
            self.home_border_x = mid_x - 1
            self.enemy_border_x = mid_x
        else:
            self.home_border_x = mid_x
            self.enemy_border_x = mid_x - 1

        self.home_boundaries = [
            (self.home_border_x, y)
            for y in range(self.height)
            if not self.walls[self.home_border_x][y]
        ]
        self.enemy_boundaries = [
            (self.enemy_border_x, y)
            for y in range(self.height)
            if not self.walls[self.enemy_border_x][y]
        ]

        # Classify the 3 Strategic Corridors
        self._build_zone_thresholds()
        self._classify_corridors()

        # Dead-end precomputation
        self._precompute_dead_ends()

        # Initialize beliefs and profile counters
        opponents = game_state.get_blue_team_indices() if self.is_red else game_state.get_red_team_indices()
        for opp in opponents:
            start_pos = game_state.get_initial_agent_position(opp)
            self.beliefs[opp] = util.Counter()
            self.opp_total_turns[opp] = 0
            self.opp_turns_as_pacman[opp] = 0
            if start_pos is not None:
                self.beliefs[opp][start_pos] = 1.0
                self.last_seen_pos[opp] = start_pos
            else:
                for p in self.legal_positions:
                    if not self.is_home_side(p):
                        self.beliefs[opp][p] = 1.0
                self.beliefs[opp].normalize()

        self.initialized = True

    def get_zone(self, y):
        """Returns which lane ('bot', 'mid' or 'top') a row belongs to."""
        lo, hi = self.zone_thresholds
        if y > hi:
            return 'top'
        if y > lo:
            return 'mid'
        return 'bot'

    def _build_zone_thresholds(self):
        # Split the openings of our border into three equal groups, so the
        # lanes adapt to whatever layout we get.
        ys = sorted(b[1] for b in self.home_boundaries)
        n = len(ys)
        if n >= 3:
            bot, mid, top = ys[:n // 3], ys[n // 3: 2 * n // 3], ys[2 * n // 3:]
            lo = (bot[-1] + mid[0]) / 2.0
            hi = (mid[-1] + top[0]) / 2.0
        elif n == 2:
            lo = hi = (ys[0] + ys[1]) / 2.0          # no middle lane
        else:
            lo, hi = -1, self.height + 1             # single lane: all 'mid'
        self.zone_thresholds = (lo, hi)

    def _classify_corridors(self):
        self.corridors = {'top': [], 'mid': [], 'bot': []}
        for b in self.home_boundaries:
            z = self.get_zone(b[1])
            self.corridors[z].append(b)

        for z in ['top', 'mid', 'bot']:
            cells = self.corridors[z]
            if cells:
                cells_sorted = sorted(cells, key=lambda c: c[1])
                self.corridor_ambush_points[z] = cells_sorted[len(cells_sorted) // 2]
            else:
                self.corridor_ambush_points[z] = None

    def _precompute_dead_ends(self):
        degree = {p: len(self.legal_neighbors[p]) for p in self.legal_positions}
        queue = deque([p for p, deg in degree.items() if deg <= 1])
        pruned = set()
        parent = {}

        while queue:
            u = queue.popleft()
            pruned.add(u)
            for v in self.legal_neighbors[u]:
                if v not in pruned:
                    degree[v] -= 1
                    parent[u] = v
                    if degree[v] == 1:
                        queue.append(v)

        for u in pruned:
            curr = u
            path = [curr]
            while curr in parent:
                curr = parent[curr]
                path.append(curr)
                if curr not in pruned:
                    break
            junction = curr
            for d, p in enumerate(reversed(path[:-1])):
                self.dead_ends[p] = (junction, len(path) - 1 - d)

    def is_home_side(self, pos):
        if pos is None:
            return True
        x, _ = pos
        mid_x = self.width // 2
        return (x < mid_x) if self.is_red else (x >= mid_x)

    def record_invasion_point(self, pos, agent, weight=1):
        if pos is None or not self.home_boundaries:
            return
        closest_b = min(self.home_boundaries, key=lambda b: agent.get_maze_distance(pos, b))
        self.entrance_stats[closest_b] += weight

    def get_opponent_team_style(self, game_state, opponents):
        pacman_count = sum(1 for opp in opponents if game_state.get_agent_state(opp).is_pacman)
        if pacman_count >= 2:
            return 'DUAL_OFFENSE'

        high_attack_count = 0
        total_sample = 0
        for opp in opponents:
            total = max(1, self.opp_total_turns[opp])
            total_sample += total
            if (self.opp_turns_as_pacman[opp] / total) > 0.35:
                high_attack_count += 1

        if high_attack_count >= 2:
            return 'DUAL_OFFENSE'
        elif high_attack_count == 0 and total_sample > 60 and pacman_count == 0:
            return 'DUAL_DEFENSE'
        return 'STANDARD'

    def update_beliefs(self, game_state, agent):
        """Tracks where each opponent probably is.  Each turn we move the
        opponent that just played, drop the cells ruled out by what we see,
        and weight the rest with the noisy distance reading (Manhattan +/- 6)."""
        my_idx = agent.index
        my_pos = game_state.get_agent_position(my_idx)
        opponents = agent.get_opponents(game_state)
        team_indices = agent.get_team(game_state)
        team_pos = [game_state.get_agent_position(t) for t in team_indices]
        team_pos = [p for p in team_pos if p is not None]
        num_agents = game_state.get_num_agents()
        just_moved = (my_idx - 1) % num_agents
        if not hasattr(self, 'prev_visible'):
            self.prev_visible = {}

        # 1. The opponent that just moved could now be in any neighbouring cell
        for opp in opponents:
            if opp != just_moved or game_state.get_agent_position(opp) is not None:
                continue
            new_belief = util.Counter()
            for p, prob in self.beliefs[opp].items():
                if prob > 0:
                    nbrs = self.legal_neighbors.get(p, [p]) + [p]
                    share = prob / len(nbrs)
                    for n in nbrs:
                        new_belief[n] += share
            self.beliefs[opp] = new_belief

        # 2. If we could see it next to us and now it is gone, it was eaten
        for opp in opponents:
            exact = game_state.get_agent_position(opp)
            prev = self.prev_visible.get(opp)
            if exact is None and prev is not None:
                if any(util.manhattan_distance(prev, tp) <= 2 for tp in team_pos):
                    start = game_state.get_initial_agent_position(opp)
                    self.beliefs[opp] = util.Counter({start: 1.0})
            self.prev_visible[opp] = exact

        # 3. A missing dot on our side tells us where an invader is
        curr_food_defending = agent.get_food_you_are_defending(game_state).as_list()
        if self.last_food_defending is not None:
            lost = set(self.last_food_defending) - set(curr_food_defending)
            for food_pos in lost:
                self.food_eaten_positions.append(food_pos)
                self.record_invasion_point(food_pos, agent, weight=2)
                hidden = [o for o in opponents if game_state.get_agent_position(o) is None]
                if hidden:
                    def mass_near(o):
                        b = self.beliefs[o]
                        return sum(v for p, v in b.items() if util.manhattan_distance(p, food_pos) <= 2)
                    inv = max(hidden, key=lambda o: (game_state.get_agent_state(o).is_pacman, mass_near(o)))
                    self.beliefs[inv] = util.Counter({food_pos: 1.0})
                    self.last_seen_pos[inv] = food_pos
                    self.opp_food_eaten[inv] += 1
        self.last_food_defending = curr_food_defending

        # 4. Use what we see and the noisy distances
        noisy_distances = game_state.get_agent_distances()
        for opp in opponents:
            self.opp_total_turns[opp] += 1
            opp_state = game_state.get_agent_state(opp)
            if opp_state.is_pacman:
                self.opp_turns_as_pacman[opp] += 1

            exact_pos = game_state.get_agent_position(opp)
            if exact_pos is not None:
                exact_pos = (int(exact_pos[0]), int(exact_pos[1]))
                self.beliefs[opp] = util.Counter({exact_pos: 1.0})
                self.last_seen_pos[opp] = exact_pos
                if self.is_home_side(exact_pos):
                    self.record_invasion_point(exact_pos, agent, weight=1)
                continue

            belief = self.beliefs[opp]
            noisy = None
            if noisy_distances is not None and opp < len(noisy_distances):
                noisy = noisy_distances[opp]
            is_pac = opp_state.is_pacman
            new_belief = util.Counter()
            for p, prob in belief.items():
                if prob <= 0:
                    continue
                # we would see it if it were this close
                if any(util.manhattan_distance(p, tp) <= 5 for tp in team_pos):
                    continue
                # pacmen are on our side, ghosts on theirs
                if self.is_home_side(p) != is_pac:
                    continue
                if noisy is not None and my_pos is not None:
                    prob *= game_state.get_distance_prob(util.manhattan_distance(my_pos, p), noisy)
                    if prob <= 0:
                        continue
                new_belief[p] = prob

            if sum(new_belief.values()) <= 0:
                # Lost track of it, start again from every possible cell
                for p in self.legal_positions:
                    if self.is_home_side(p) != is_pac:
                        continue
                    if any(util.manhattan_distance(p, tp) <= 5 for tp in team_pos):
                        continue
                    w = 1.0
                    if noisy is not None and my_pos is not None:
                        w = game_state.get_distance_prob(util.manhattan_distance(my_pos, p), noisy)
                    if w > 0:
                        new_belief[p] = w
                if sum(new_belief.values()) <= 0:
                    for p in self.legal_positions:
                        if self.is_home_side(p) != is_pac:
                            new_belief[p] = 1.0
            new_belief.normalize()
            self.beliefs[opp] = new_belief
            self.last_seen_pos[opp] = new_belief.arg_max()

    def belief_confidence(self, opp_index, radius=2):
        """Probability mass within `radius` (manhattan) of the most likely cell."""
        b = self.beliefs.get(opp_index)
        if not b:
            return 0.0
        c = b.arg_max()
        return sum(v for p, v in b.items() if util.manhattan_distance(p, c) <= radius)

    def get_most_likely_pos(self, opp_index):
        if opp_index in self.beliefs and self.beliefs[opp_index]:
            return self.beliefs[opp_index].arg_max()
        return self.last_seen_pos.get(opp_index, None)


# Base Tactical Agent

class TacticalCaptureAgent(CaptureAgent):
    """
    Base class providing tactical utilities, BFS pathfinding, dead-end validation,
    strict home-boundary enforcement, and score interpretation.
    """
    HIDDEN_GHOST_CONFIDENCE = 0.5
    CAGED_AFTER = 6           # turns pinned on their side before we call it trapped
    STANDOFF_AFTER = 16       # turns stuck at the border before trying other entrances
    STANDOFF_RADIUS = 6
    STANDOFF_SAFE_MARGIN = 2  # moves ahead of the guard we want before crossing
    POWER_MARGIN = 3          # spare moves when racing the scared timer home
    RETURN_AT = 10           # dots carried before heading home
    ASSIST_RADIUS = 6

    def __init__(self, index, time_for_computing=.1, shared_state=None):
        super().__init__(index, time_for_computing)
        self.shared_state = shared_state
        self.recent_positions = deque(maxlen=8)

    def register_initial_state(self, game_state):
        super().register_initial_state(game_state)
        if self.shared_state is None:
            self.shared_state = SharedTeamState(self.red)
        # Reset shared memory once per match, including repeated layouts.
        # Both teammates keep the same shared object.
        registered = getattr(self.shared_state, '_registered_agents', set())
        if self.index in registered:
            self.shared_state.__init__(self.red)
            registered = set()
        registered.add(self.index)
        self.shared_state._registered_agents = registered
        self.recent_positions.clear()
        self.observation_history = []
        if hasattr(self, 'patrol_index'):
            self.patrol_index = 0
        self.shared_state.setup(game_state, self.red, self.distancer)

    def is_home_side(self, pos):
        if pos is None:
            return True
        x, _ = pos
        mid_x = self.shared_state.width // 2
        return (x < mid_x) if self.red else (x >= mid_x)

    def is_winning(self, game_state):
        raw_score = game_state.get_score()
        return (raw_score > 0) if self.red else (raw_score < 0)

    def get_team_score(self, game_state):
        raw_score = game_state.get_score()
        return raw_score if self.red else -raw_score

    def get_successor(self, game_state, action):
        successor = game_state.generate_successor(self.index, action)
        pos = successor.get_agent_state(self.index).get_position()
        if pos != nearest_point(pos):
            return successor.generate_successor(self.index, action)
        return successor

    def get_dangerous_ghosts(self, game_state):
        dangerous = []
        my_pos = game_state.get_agent_position(self.index)
        for opp in self.get_opponents(game_state):
            opp_state = game_state.get_agent_state(opp)
            if not opp_state.is_pacman:
                scared = opp_state.scared_timer
                if scared <= 2:
                    pos = opp_state.get_position()
                    if pos is None:
                        # We can't see it, so only count it if we are fairly
                        # sure where it is
                        if self.shared_state.belief_confidence(opp, 2) < self.HIDDEN_GHOST_CONFIDENCE:
                            continue
                        pos = self.shared_state.get_most_likely_pos(opp)
                        if pos is not None and self.is_home_side(pos):
                            pos = None
                    if pos is not None and not self.is_home_side(pos) and my_pos is not None:
                        dist = self.get_maze_distance(my_pos, pos)
                        dangerous.append((pos, dist, scared))
        return dangerous

    def get_scared_ghosts(self, game_state):
        scared_ghosts = []
        my_pos = game_state.get_agent_position(self.index)
        for opp in self.get_opponents(game_state):
            opp_state = game_state.get_agent_state(opp)
            if not opp_state.is_pacman and opp_state.scared_timer > 2:
                pos = opp_state.get_position()
                if pos is not None and not self.is_home_side(pos) and my_pos is not None:
                    dist = self.get_maze_distance(my_pos, pos)
                    scared_ghosts.append((pos, dist, opp_state.scared_timer))
        return scared_ghosts

    def get_invaders(self, game_state):
        invaders = []
        my_pos = game_state.get_agent_position(self.index)
        for opp in self.get_opponents(game_state):
            opp_state = game_state.get_agent_state(opp)
            pos = opp_state.get_position()
            is_pac = opp_state.is_pacman
            carrying = opp_state.num_carrying

            if pos is not None:
                if is_pac or self.is_home_side(pos):
                    dist = self.get_maze_distance(my_pos, pos)
                    invaders.append((opp, pos, dist, carrying))
            else:
                b_pos = self.shared_state.get_most_likely_pos(opp)
                if is_pac and b_pos is not None and self.is_home_side(b_pos):
                    dist = self.get_maze_distance(my_pos, b_pos)
                    invaders.append((opp, b_pos, dist, carrying))
                elif not is_pac and b_pos is not None and self.is_home_side(b_pos):
                    prob_on_home = sum(
                        self.shared_state.beliefs[opp][p]
                        for p in self.shared_state.beliefs[opp]
                        if self.is_home_side(p)
                    )
                    if prob_on_home > 0.4:
                        dist = self.get_maze_distance(my_pos, b_pos)
                        invaders.append((opp, b_pos, dist, carrying))
        return invaders

    def bfs_shortest_path(self, start_pos, target_positions, forbidden_positions=None):
        if not target_positions or start_pos is None:
            return None, float('inf'), None

        targets = set(target_positions)
        if start_pos in targets:
            return Directions.STOP, 0, start_pos

        forbidden = set(forbidden_positions) if forbidden_positions else set()
        queue = deque([(start_pos, None, 0)])
        visited = {start_pos}

        while queue:
            curr, first_action, dist = queue.popleft()
            if curr in targets:
                return first_action, dist, curr

            x, y = curr
            for action in [Directions.NORTH, Directions.SOUTH, Directions.EAST, Directions.WEST]:
                dx, dy = Actions.direction_to_vector(action)
                next_pos = (int(x + dx), int(y + dy))

                if next_pos not in visited and next_pos not in forbidden:
                    if next_pos in self.shared_state.legal_neighbors.get(curr, []):
                        visited.add(next_pos)
                        act = first_action if first_action is not None else action
                        queue.append((next_pos, act, dist + 1))

        return None, float('inf'), None

    def is_dead_end_safe(self, my_pos, target_pos, dangerous_ghosts):
        if target_pos not in self.shared_state.dead_ends:
            return True

        junction, depth = self.shared_state.dead_ends[target_pos]
        dist_to_target = self.get_maze_distance(my_pos, target_pos)
        escape_steps = dist_to_target + depth

        for g_pos, _, scared in dangerous_ghosts:
            if scared <= 2:
                ghost_dist_to_junction = self.get_maze_distance(g_pos, junction)
                if ghost_dist_to_junction <= escape_steps + 1:
                    return False
        return True

    def side_bfs(self, src, home):
        """BFS distances from src staying on one half of the map."""
        src = (int(src[0]), int(src[1]))
        tid = getattr(self, '_turn_id', 0)
        cache = getattr(self, '_side_bfs_cache', None)
        if cache is None or cache[0] != tid:
            cache = (tid, {})
            self._side_bfs_cache = cache
        key = (src, home)
        if key in cache[1]:
            return cache[1][key]
        nbrs = self.shared_state.legal_neighbors
        dist = {src: 0}
        q = deque([src])
        while q:
            u = q.popleft()
            for v in nbrs.get(u, ()):
                if v not in dist and self.is_home_side(v) == home:
                    dist[v] = dist[u] + 1
                    q.append(v)
        cache[1][key] = dist
        return dist

    def home_bfs(self, src):
        """BFS distances from src staying on our half."""
        src = (int(src[0]), int(src[1]))
        cache = getattr(self, '_home_bfs_cache', None)
        tid = getattr(self, '_turn_id', 0)
        if cache is None or cache[0] != tid:
            cache = (tid, {})
            self._home_bfs_cache = cache
        if src in cache[1]:
            return cache[1][src]
        nbrs = self.shared_state.legal_neighbors
        dist = {src: 0}
        q = deque([src])
        while q:
            u = q.popleft()
            for v in nbrs.get(u, ()):
                if v not in dist and self.is_home_side(v):
                    dist[v] = dist[u] + 1
                    q.append(v)
        cache[1][src] = dist
        return dist

    def get_lethal_positions(self, dangerous_ghosts):
        lethal = set()
        for g_pos, dist, scared in dangerous_ghosts:
            if scared <= 1 and dist <= 3:
                lethal.add(g_pos)
                for nbr in self.shared_state.legal_neighbors.get(g_pos, []):
                    lethal.add(nbr)
        for h in self.shared_state.home_boundaries:
            lethal.discard(h)
        return lethal

    def choose_safe_return_action(self, game_state, my_pos, dangerous_ghosts):
        lethal_positions = self.get_lethal_positions(dangerous_ghosts)

        scored_boundaries = []
        for h in self.shared_state.home_boundaries:
            dist_to_h = self.get_maze_distance(my_pos, h)
            min_g_to_h = min(
                [self.get_maze_distance(g_pos, h) for g_pos, _, _ in dangerous_ghosts],
                default=999
            )
            safety_margin = min_g_to_h - dist_to_h
            score = dist_to_h - max(0, safety_margin) * 2.0
            scored_boundaries.append((score, h))

        scored_boundaries.sort()
        best_goals = [h for _, h in scored_boundaries[:4]]

        action, dist, _ = self.bfs_shortest_path(
            my_pos, best_goals,
            forbidden_positions=lethal_positions
        )
        if action is not None:
            return action

        action, dist, _ = self.bfs_shortest_path(my_pos, best_goals)
        return action

    def get_anti_oscillation_penalty(self, next_pos, action, current_direction):
        penalty = 0.0
        if action == Directions.STOP:
            penalty += 50.0

        if current_direction is not None and current_direction != Directions.STOP:
            rev = Directions.REVERSE.get(current_direction, None)
            if action == rev:
                penalty += 4.0

        count = self.recent_positions.count(next_pos)
        if count > 0:
            penalty += count * 15.0

        return penalty


# Offensive Tactical Agent

class OffensiveTacticalAgent(TacticalCaptureAgent):
    """
    Offensive agent (layout-independent: all map features are derived at startup).
    Features:
    - Seppuku countermeasure: breaks out of dead-end caging by charging ghost to respawn.
    - 3-Sector dynamic evaluation: targets open, high-density sectors ('top', 'mid', 'bot').
    - Opponent profile awareness: rushes capsule against turtling teams.
    - Flanking escapes: exits via alternate corridors when pursued.
    """
    def choose_action(self, game_state):
        self.shared_state.update_beliefs(game_state, self)

        my_state = game_state.get_agent_state(self.index)
        my_pos = my_state.get_position()
        self.recent_positions.append(my_pos)

        legal_actions = game_state.get_legal_actions(self.index)
        legal_actions = [a for a in legal_actions if a != Directions.STOP] or [Directions.STOP]

        # Are we trapped on their side?  (barely moving with a ghost next to us)
        # If so the defender knows it can go and raid.
        self._pos_hist = getattr(self, '_pos_hist', deque(maxlen=12))
        self._pos_hist.append(my_pos)
        near_ghost = any(d <= 3 for _, d, _ in self.get_dangerous_ghosts(game_state))
        pinned = (my_state.is_pacman and near_ghost and len(self._pos_hist) == 12
                  and len(set(self._pos_hist)) <= 4)
        self._caged_turns = getattr(self, '_caged_turns', 0) + 1 if pinned else 0
        self.shared_state.attacker_caged = self._caged_turns >= self.CAGED_AFTER

        food_grid = self.get_food(game_state)
        food_list = food_grid.as_list()
        food_left = len(food_list)
        capsules = self.get_capsules(game_state)
        carrying = my_state.num_carrying
        time_left = game_state.data.timeleft // 4

        dangerous_ghosts = self.get_dangerous_ghosts(game_state)
        min_ghost_dist = min([d for _, d, _ in dangerous_ghosts], default=999)

        min_dist_to_home = min(
            [self.get_maze_distance(my_pos, h) for h in self.shared_state.home_boundaries],
            default=1
        )

        # Decision 0: Anti-Caging Seppuku Countermeasure
        # Only commit seppuku if strictly locked in a 2-tile oscillation cage
        # with zero carrying food!
        seppuku_needed, seppuku_action = self.check_seppuku_needed(my_pos, dangerous_ghosts, carrying)
        if seppuku_needed and seppuku_action in legal_actions:
            return seppuku_action

        # Decision 0b: help kill a nearby invader while we are a ghost at home.
        self._turn_id = getattr(self, '_turn_id', 0) + 1
        assist = self.choose_assist_action(game_state, my_pos)
        if assist is not None:
            return assist

        # Decision 0c: stuck at the border with a ghost watching us
        if my_state.is_pacman or not self.guard_in_view(game_state, my_pos):
            self._stuck_turns = 0
        else:
            self._stuck_turns = getattr(self, '_stuck_turns', 0) + 1
        if (not my_state.is_pacman and carrying == 0
                and self._stuck_turns >= self.STANDOFF_AFTER):
            act = self.choose_standoff_action(game_state, my_pos)
            if act is not None:
                return act

        # Decision 1: End-Game Lockdown
        if time_left <= 50 and self.is_winning(game_state) and carrying == 0:
            action = self.choose_safe_return_action(game_state, my_pos, dangerous_ghosts)
            if action in legal_actions:
                return action

        # Decision 2: Immediate Critical Return
        must_return_win = (food_left <= 2 and carrying > 0)
        must_return_clock = (carrying > 0 and time_left <= min_dist_to_home + 4)
        # While every opponent is scared for longer than our trip home there is
        # no danger, so keep eating.
        power_left = min(game_state.get_agent_state(o).scared_timer for o in self.get_opponents(game_state))
        in_power = power_left > min_dist_to_home + self.POWER_MARGIN
        power_ending = (0 < power_left <= min_dist_to_home + self.POWER_MARGIN
                        and carrying >= 3)
        # If a ghost has been blocking our way home for a while, stop trying to
        # get past it and keep eating somewhere else.
        pinned = getattr(self, '_caged_turns', 0) >= self.CAGED_AFTER
        should_return_carrying = ((carrying >= self.RETURN_AT and not in_power) or power_ending
                                  or (carrying >= 1 and min_ghost_dist <= 3 and not pinned))

        if must_return_win or must_return_clock or should_return_carrying:
            action = self.choose_safe_return_action(game_state, my_pos, dangerous_ghosts)
            if action is not None:
                return action

        # Decision 3: Hunt Scared Ghost
        scared_ghosts = self.get_scared_ghosts(game_state)
        if scared_ghosts:
            closest_scared = min(scared_ghosts, key=lambda g: g[1])
            g_pos, g_dist, s_timer = closest_scared
            if g_dist <= 4 and s_timer > g_dist + 2:
                action, dist, _ = self.bfs_shortest_path(my_pos, [g_pos])
                if action in legal_actions:
                    return action

        # Decision 4: Capsule Rush (or Against Turtling Opponents)
        opponents = self.get_opponents(game_state)
        opp_style = self.shared_state.get_opponent_team_style(game_state, opponents)
        turtle_capsule_rush = (capsules and opp_style == 'DUAL_DEFENSE')

        if (capsules and min_ghost_dist <= 5) or turtle_capsule_rush:
            safe_capsules = []
            for cap in capsules:
                cap_dist = self.get_maze_distance(my_pos, cap)
                ghost_can_reach_first = any(
                    self.get_maze_distance(g_pos, cap) <= cap_dist
                    for g_pos, _, _ in dangerous_ghosts
                )
                if not ghost_can_reach_first or turtle_capsule_rush:
                    safe_capsules.append((cap_dist, cap))

            if safe_capsules:
                safe_capsules.sort()
                best_cap = safe_capsules[0][1]
                action, dist, _ = self.bfs_shortest_path(
                    my_pos, [best_cap],
                    forbidden_positions=self.get_lethal_positions(dangerous_ghosts)
                )
                if action in legal_actions:
                    return action

        # Decision 5: Strategic Food Collection with 3-Sector Optimization
        action = self.choose_offensive_move(game_state, my_pos, food_list, capsules, dangerous_ghosts, opp_style)
        if action in legal_actions:
            return action

        return self.choose_fallback_action(game_state, legal_actions, dangerous_ghosts)

    def choose_assist_action(self, game_state, my_pos):
        """If we are a ghost at home and an invader is close, help catch it."""
        me = game_state.get_agent_state(self.index)
        n_inv = sum(1 for o in self.get_opponents(game_state) if game_state.get_agent_state(o).is_pacman)
        double = n_inv >= 2
        if double and me.is_pacman and me.num_carrying <= 2 and me.scared_timer == 0:
            # Both opponents are on our side, one defender is not enough
            return self.choose_safe_return_action(game_state, my_pos, self.get_dangerous_ghosts(game_state))
        if me.is_pacman or me.scared_timer > 0 or me.num_carrying > 0:
            return None
        my_pos = (int(my_pos[0]), int(my_pos[1]))
        radius = 99 if double else self.ASSIST_RADIUS
        targets = []
        for opp in self.get_opponents(game_state):
            st = game_state.get_agent_state(opp)
            p = st.get_position()
            if p is None or not st.is_pacman:
                continue
            p = (int(p[0]), int(p[1]))
            d = self.home_bfs(p).get(my_pos)
            if d is not None and d <= radius:
                targets.append((d, p))
        if not targets:
            return None
        _, inv = min(targets)
        d_from_inv = self.home_bfs(inv)
        exits = [b for b in self.shared_state.home_boundaries if b in d_from_inv]
        best, best_key = None, None
        for a in game_state.get_legal_actions(self.index):
            dx, dy = Actions.direction_to_vector(a)
            q = (int(my_pos[0] + dx), int(my_pos[1] + dy))
            if not self.is_home_side(q):
                continue
            d_q = self.home_bfs(q)
            margin = min([d_from_inv[b] - d_q.get(b, 999) for b in exits], default=1)
            if q == inv:
                return a  # eat it
            key = (0 if margin >= 1 else 1 - margin, d_from_inv.get(q, 999),
                   1 if a == Directions.STOP else 0)
            if best_key is None or key < best_key:
                best, best_key = a, key
        return best

    def guard_in_view(self, game_state, my_pos):
        for o in self.get_opponents(game_state):
            st = game_state.get_agent_state(o)
            p = st.get_position()
            if (p is not None and not st.is_pacman and st.scared_timer <= 2 and not self.is_home_side(p)
                    and self.get_maze_distance(my_pos, p) <= self.STANDOFF_RADIUS):
                return True
        return False

    def choose_standoff_action(self, game_state, my_pos):
        """Finds a way across when a ghost is guarding the border.  We pick the
        entrance where we arrive furthest ahead of the guards (they have to walk
        around on their own side) and only cross when the lead is big enough.
        A capsule we can reach before the guards is taken straight away."""
        ss = self.shared_state
        my_pos = (int(my_pos[0]), int(my_pos[1]))
        guards = []
        for o in self.get_opponents(game_state):
            st = game_state.get_agent_state(o)
            p = st.get_position()
            if p is None or st.is_pacman or st.scared_timer > 2:
                continue
            p = (int(p[0]), int(p[1]))
            if not self.is_home_side(p):
                guards.append(p)
        if not guards:
            return None
        if min(self.get_maze_distance(my_pos, g) for g in guards) > self.STANDOFF_RADIUS:
            return None

        dx = 1 if self.red else -1
        my_home = self.side_bfs(my_pos, True)
        g_maps = [self.side_bfs(g, False) for g in guards]
        BIG = 999

        def guard_time(cell):
            return min(m.get(cell, BIG) for m in g_maps)

        # 1. capsule we can grab before any guard can get there
        for cap in sorted(self.get_capsules(game_state), key=lambda c: self.get_maze_distance(my_pos, c)):
            d_me = self.get_maze_distance(my_pos, cap)
            if d_me <= 12 and guard_time(cap) > d_me + 1:
                act, _, _ = self.bfs_shortest_path(my_pos, [cap], self.get_lethal_positions(
                    [(g, self.get_maze_distance(my_pos, g), 0) for g in guards]))
                if act is not None and act != Directions.STOP:
                    return act

        # 2. door with the best head start
        doors = []
        for b in ss.home_boundaries:
            e = (b[0] + dx, b[1])
            if e not in ss.legal_neighbors or b not in my_home:
                continue
            margin = guard_time(e) - (my_home[b] + 1)
            doors.append((margin, -my_home[b], b, e))
        if not doors:
            return None
        margin, _, door, entry = max(doors)

        if my_pos == door:
            if margin >= self.STANDOFF_SAFE_MARGIN:
                return Directions.EAST if self.red else Directions.WEST
            # Not safe here yet, so move to another entrance and drag the guard along
            others = [d for d in doors if d[2] != door]
            if not others:
                return None
            door = max(others)[2]
        elif margin >= self.STANDOFF_SAFE_MARGIN and my_home[door] <= 1:
            pass
        # walk to the chosen door on our own side
        enemy_cells = {p for p in ss.legal_positions if not self.is_home_side(p)}
        act, _, _ = self.bfs_shortest_path(my_pos, [door], enemy_cells)
        if act is None or act == Directions.STOP:
            return None
        return act

    def check_seppuku_needed(self, my_pos, dangerous_ghosts, carrying):
        """
        Detects if our Pacman is genuinely trapped in a cage (dead end) with an enemy ghost
        camping the exit. Only commits seppuku if carrying == 0 and strictly oscillating
        between 2 tiles for at least 8 moves, guaranteeing zero accidental suicides.
        """
        if my_pos not in self.shared_state.dead_ends or carrying > 0:
            return False, None

        if len(self.recent_positions) < 8:
            return False, None

        # Verify strict 2-tile oscillation: A, B, A, B, A, B, A, B
        p = list(self.recent_positions)
        is_oscillating = (
            p[-1] == p[-3] == p[-5] == p[-7] and
            p[-2] == p[-4] == p[-6] == p[-8] and
            p[-1] != p[-2]
        )
        if not is_oscillating:
            return False, None

        junction, depth = self.shared_state.dead_ends[my_pos]
        ghost_blocking = any(
            self.get_maze_distance(g_pos, junction) <= 1
            for g_pos, _, scared in dangerous_ghosts
            if scared <= 1
        )
        if ghost_blocking:
            action, _, _ = self.bfs_shortest_path(my_pos, [junction])
            return True, action

        return False, None

    def choose_offensive_move(self, game_state, my_pos, food_list, capsules, dangerous_ghosts, opp_style):
        lethal_positions = self.get_lethal_positions(dangerous_ghosts)

        if opp_style == 'DUAL_OFFENSE' and not dangerous_ghosts:
            lethal_positions = set()

        safe_food = []
        for food in food_list:
            if opp_style == 'DUAL_OFFENSE' or self.is_dead_end_safe(my_pos, food, dangerous_ghosts):
                safe_food.append(food)

        if not safe_food:
            if capsules:
                act, _, _ = self.bfs_shortest_path(my_pos, capsules, lethal_positions)
                if act is not None:
                    return act
            if not game_state.get_agent_state(self.index).is_pacman:
                # We are still at home, so try to get in through another entrance.
                return self.choose_entry_action(my_pos, dangerous_ghosts)
            return self.choose_safe_return_action(game_state, my_pos, dangerous_ghosts)

        # 3-Zone Analysis: 'top', 'mid', 'bot'
        zones = {'top': [], 'mid': [], 'bot': []}
        for f in safe_food:
            z = self.shared_state.get_zone(f[1])
            zones[z].append(f)

        ghost_in_zone = {'top': False, 'mid': False, 'bot': False}
        for g_pos, dist, scared in dangerous_ghosts:
            if scared <= 2:
                gz = self.shared_state.get_zone(g_pos[1])
                ghost_in_zone[gz] = True
                for z_name, corr_cells in self.shared_state.corridors.items():
                    if any(self.get_maze_distance(g_pos, c) <= 3 for c in corr_cells):
                        ghost_in_zone[z_name] = True

        capsule_in_zone = {'top': False, 'mid': False, 'bot': False}
        for cap in capsules:
            cz = self.shared_state.get_zone(cap[1])
            capsule_in_zone[cz] = True

        zone_scores = {}
        for z_name in ['top', 'mid', 'bot']:
            food_count = len(zones[z_name])
            score = food_count * 3.0
            if capsule_in_zone[z_name]:
                score += 8.0
            if ghost_in_zone[z_name]:
                score -= 16.0
            zone_scores[z_name] = score

        best_zone = max(zone_scores, key=zone_scores.get)

        scored_food = []
        for food in safe_food:
            dist = self.get_maze_distance(my_pos, food)
            cluster_count = sum(
                1 for other in safe_food
                if other != food and self.get_maze_distance(food, other) <= 3
            )
            score = dist - (cluster_count * 0.8)

            fz = self.shared_state.get_zone(food[1])
            if fz == best_zone:
                score -= 6.0
            if ghost_in_zone[fz]:
                score += 12.0

            scored_food.append((score, food))

        scored_food.sort()
        candidate_targets = [f for _, f in scored_food[:5]]

        action, dist, target_reached = self.bfs_shortest_path(
            my_pos, candidate_targets,
            forbidden_positions=lethal_positions
        )
        if action is not None:
            return action

        action, dist, _ = self.bfs_shortest_path(my_pos, safe_food)
        return action

    def choose_entry_action(self, my_pos, dangerous_ghosts):
        """Walks along our side to the entrance furthest from the guards."""
        ss = self.shared_state
        dx = 1 if self.red else -1
        entries = [b for b in ss.home_boundaries if (b[0] + dx, b[1]) in ss.legal_neighbors]
        if not entries:
            return None
        my_pos = (int(my_pos[0]), int(my_pos[1]))
        target = getattr(self, '_entry_target', None)
        ttl = getattr(self, '_entry_ttl', 0)
        if target is None or ttl <= 0 or my_pos == target:
            def score(b):
                gd = min([self.get_maze_distance((b[0] + dx, b[1]), g) for g, _, _ in dangerous_ghosts],
                         default=20)
                return -2.0 * min(gd, 10) + 0.5 * self.get_maze_distance(my_pos, b)
            target = min(entries, key=score)
            self._entry_target = target
            self._entry_ttl = 12
        self._entry_ttl -= 1
        if my_pos == target:
            # At the entrance: go in if it is safe
            nxt = (target[0] + dx, target[1])
            if nxt not in self.get_lethal_positions(dangerous_ghosts):
                return Directions.EAST if self.red else Directions.WEST
            return None
        home_only = {p for p in ss.legal_positions if not self.is_home_side(p)}
        action, _, _ = self.bfs_shortest_path(my_pos, [target], home_only)
        return action

    def choose_fallback_action(self, game_state, legal_actions, dangerous_ghosts):
        best_action = None
        best_val = -float('inf')
        curr_dir = game_state.get_agent_state(self.index).configuration.direction

        for action in legal_actions:
            successor = self.get_successor(game_state, action)
            next_pos = successor.get_agent_state(self.index).get_position()

            if dangerous_ghosts:
                min_g = min(self.get_maze_distance(next_pos, g_pos) for g_pos, _, _ in dangerous_ghosts)
            else:
                min_g = 10

            dist_home = min(self.get_maze_distance(next_pos, h) for h in self.shared_state.home_boundaries)

            val = (min_g * 10.0) - dist_home
            val -= self.get_anti_oscillation_penalty(next_pos, action, curr_dir)

            if val > best_val:
                best_val = val
                best_action = action

        return best_action or random.choice(legal_actions)


# Defensive Tactical Agent

class DefensiveTacticalAgent(TacticalCaptureAgent):
    """
    Defensive agent (layout-independent: all map features are derived at startup).
    Features:
    - Relentless Interception & Elimination: Destroys invaders before they can score.
    - True Deadlock Caging: If an invader has 0 food, depth <= 2, and no food left in pocket,
      holds the doorway to neutralize them without allowing respawn.
    - Home Power Capsule Protection: guards whichever of our capsules an invader nears.
    - Pre-Emptive Bottleneck Ambush: Rushes to corridor bottleneck when opponent nears border.
    - Strict Home Boundary Lock: Never crosses into enemy territory.
    """
    def __init__(self, index, time_for_computing=.1, shared_state=None):
        super().__init__(index, time_for_computing, shared_state)
        self.patrol_index = 0

    def get_home_actions(self, game_state):
        actions = game_state.get_legal_actions(self.index)
        home_actions = []
        for a in actions:
            if a == Directions.STOP:
                continue
            succ = self.get_successor(game_state, a)
            succ_pos = succ.get_agent_state(self.index).get_position()
            if self.is_home_side(succ_pos):
                home_actions.append(a)

        if home_actions:
            return home_actions
        return [Directions.STOP]

    def bfs_shortest_path_home(self, start_pos, target_positions, extra_forbidden=None):
        forbidden = set(extra_forbidden) if extra_forbidden else set()
        for p in self.shared_state.legal_positions:
            if not self.is_home_side(p):
                forbidden.add(p)
        return self.bfs_shortest_path(start_pos, target_positions, forbidden_positions=forbidden)

    def raid_step(self, game_state, my_state, invaders):
        """Used while our attacker is trapped on their side.  Both of their
        agents are busy guarding it, so the defender can go and eat.  It comes
        back as soon as someone crosses into our half or a ghost gets close."""
        opps = self.get_opponents(game_state)
        threat = bool(invaders) or any(game_state.get_agent_state(o).is_pacman for o in opps)
        my_pos = my_state.get_position()
        on_enemy_side = not self.is_home_side(my_pos)
        dangerous = self.get_dangerous_ghosts(game_state)
        time_left = game_state.data.timeleft // 4

        if on_enemy_side:
            near = min([d for _, d, _ in dangerous], default=99)
            if (threat or my_state.num_carrying >= OriginalOffensiveTacticalAgent.RETURN_AT
                    or near <= 3 or time_left < 40 or my_state.scared_timer > 0):
                return self.choose_safe_return_action(game_state, my_pos, dangerous)
        elif threat or time_left < 60 or my_state.scared_timer > 0:
            return None

        # Food that is safe to grab and not right next to our trapped attacker
        food = self.get_food(game_state).as_list()
        mate = [game_state.get_agent_position(t) for t in self.get_team(game_state) if t != self.index]
        mate = mate[0] if mate and mate[0] is not None else None
        cands = []
        for f in food:
            if not self.is_dead_end_safe(my_pos, f, dangerous):
                continue
            if mate is not None and self.get_maze_distance(mate, f) <= 3:
                continue
            if min([self.get_maze_distance(f, g) for g, _, _ in dangerous], default=99) <= 2:
                continue
            cands.append(f)

        action = None
        if cands:
            action, _, _ = self.bfs_shortest_path(my_pos, cands, self.get_lethal_positions(dangerous))
        if action is None or action == Directions.STOP:
            if on_enemy_side:
                return self.choose_safe_return_action(game_state, my_pos, dangerous)
            return None
        return action

    def choose_action(self, game_state):
        self._turn_id = getattr(self, '_turn_id', 0) + 1
        self.shared_state.update_beliefs(game_state, self)

        my_state = game_state.get_agent_state(self.index)
        my_pos = my_state.get_position()
        self.recent_positions.append(my_pos)

        legal_home_actions = self.get_home_actions(game_state)
        invaders = self.get_invaders(game_state)
        scared_timer = my_state.scared_timer

        # Case 0: Raid while our attacker is trapped, or get back home
        raid_action = None
        if getattr(self.shared_state, 'attacker_caged', False):
            raid_action = self.raid_step(game_state, my_state, invaders)
        if raid_action is None and not self.is_home_side(my_state.get_position()):
            raid_action = self.choose_safe_return_action(game_state, my_state.get_position(),
                                                         self.get_dangerous_ghosts(game_state))
        if raid_action is not None:
            return raid_action

        # Case 1: Scared Defense (Enemy ate power capsule)
        if scared_timer > 1 and invaders:
            action = self.choose_scared_defense_action(game_state, my_pos, invaders, legal_home_actions)
            if action in legal_home_actions:
                return action

        # Case 2: Protect Our Home Power Capsule
        home_capsules = self.get_capsules_you_are_defending(game_state)
        if home_capsules and invaders:
            # Guard the capsule an invader is closest to.
            threats = [(self.get_maze_distance(inv[1], c), c) for inv in invaders for c in home_capsules]
            d_threat, target_cap = min(threats)
            threat_invader = d_threat <= 5 and self.get_maze_distance(my_pos, target_cap) < d_threat + 3
            if threat_invader:
                action, _, _ = self.bfs_shortest_path_home(my_pos, [target_cap])
                if action in legal_home_actions:
                    return action

        # Case 3: Interception & Tactical Caging
        if invaders:
            invaders.sort(key=lambda inv: (-inv[3], inv[2]))
            target_opp, inv_pos, inv_dist, carrying = invaders[0]

            # Dead-end Caging Logic:
            # ONLY cage if:
            # 1. Invader has 0 food
            # 2. There is ZERO defending food inside that dead-end branch
            # 3. Branch depth <= 2
            # 4. Only 1 invader on our side
            if inv_pos in self.shared_state.dead_ends and self.is_home_side(inv_pos):
                junction, depth = self.shared_state.dead_ends[inv_pos]
                food_defending = self.get_food_you_are_defending(game_state).as_list()

                # Check if there is any defended food inside this dead-end branch
                food_in_branch = any(
                    f in self.shared_state.dead_ends and self.shared_state.dead_ends[f][0] == junction
                    for f in food_defending
                )

                if self.is_home_side(junction) and carrying == 0 and not food_in_branch and depth <= 2:
                    if my_pos == junction:
                        if len(invaders) > 1:
                            action, _, _ = self.bfs_shortest_path_home(my_pos, [inv_pos])
                            if action in legal_home_actions:
                                return action
                        else:
                            # Hold the doorway to contain the harmless 0-food invader!
                            if Directions.STOP in game_state.get_legal_actions(self.index):
                                return Directions.STOP
                    else:
                        action, _, _ = self.bfs_shortest_path_home(my_pos, [junction])
                        if action in legal_home_actions:
                            return action

            # Otherwise: Relentlessly intercept and eliminate the invader!
            action = self.intercept_invader(game_state, my_pos, inv_pos, carrying, legal_home_actions)
            if action in legal_home_actions or action == Directions.STOP:
                return action

        # Case 4: Food Eaten Response (Investigate recently eaten food)
        if self.shared_state.food_eaten_positions:
            investigate_pos = self.shared_state.food_eaten_positions[-1]
            if self.is_home_side(investigate_pos) and self.get_maze_distance(my_pos, investigate_pos) > 1:
                action, _, _ = self.bfs_shortest_path_home(my_pos, [investigate_pos])
                if action in legal_home_actions:
                    return action

        # Case 5: Pre-Emptive Corridor Ambush & Patrol
        action = self.patrol_chokepoints(game_state, my_pos, legal_home_actions)
        if action in legal_home_actions:
            return action

        return random.choice(legal_home_actions)

    def intercept_invader(self, game_state, my_pos, inv_pos, carrying, legal_home_actions):
        """Moves towards the invader.  If it is carrying food we also make sure
        we can reach every exit before it does, so it cannot get home."""
        if not self.is_home_side(inv_pos):
            inv_pos = min(self.shared_state.home_boundaries, key=lambda b: self.get_maze_distance(inv_pos, b))
        inv_pos = (int(inv_pos[0]), int(inv_pos[1]))

        my_pos = (int(my_pos[0]), int(my_pos[1]))
        candidates = []
        for a in legal_home_actions:
            dx, dy = Actions.direction_to_vector(a)
            candidates.append((a, (int(my_pos[0] + dx), int(my_pos[1] + dy))))
        if Directions.STOP in game_state.get_legal_actions(self.index):
            candidates.append((Directions.STOP, my_pos))

        # Distances on our half only, since the defender does not cross over
        d_from_inv = self.home_bfs(inv_pos)
        BIG = 999
        exit_cells = [b for b in self.shared_state.home_boundaries if b in d_from_inv]

        def rank(item):
            a, q = item
            d_inv = d_from_inv.get(q, BIG)
            if q == inv_pos:
                return (-1, 0, 0)  # we eat it
            margin_pen = 0
            if carrying > 0 and exit_cells:
                d_q = self.home_bfs(q)
                margin = min(d_from_inv[b] - d_q.get(b, BIG) for b in exit_cells)
                margin_pen = 0 if margin >= 1 else (1 - margin)
            stop_pen = 0.5 if a == Directions.STOP else 0.0
            return (margin_pen, d_inv + stop_pen, self.recent_positions.count(q))

        if candidates:
            return min(candidates, key=rank)[0]
        action, _, _ = self.bfs_shortest_path_home(my_pos, [inv_pos])
        return action

    def choose_scared_defense_action(self, game_state, my_pos, invaders, legal_home_actions):
        best_action = None
        best_val = -float('inf')
        curr_dir = game_state.get_agent_state(self.index).configuration.direction

        for action in legal_home_actions:
            successor = self.get_successor(game_state, action)
            next_pos = successor.get_agent_state(self.index).get_position()

            if not self.is_home_side(next_pos):
                continue

            min_inv_dist = min(self.get_maze_distance(next_pos, inv[1]) for inv in invaders)

            if min_inv_dist <= 1:
                val = -1000.0
            else:
                val = -abs(min_inv_dist - 2.5) * 10.0

            val -= self.get_anti_oscillation_penalty(next_pos, action, curr_dir)

            if val > best_val:
                best_val = val
                best_action = action

        return best_action or random.choice(legal_home_actions)

    def patrol_chokepoints(self, game_state, my_pos, legal_home_actions):
        food_defending = self.get_food_you_are_defending(game_state).as_list()
        boundaries = self.shared_state.home_boundaries

        if not boundaries:
            return random.choice(legal_home_actions)

        # Detect which corridor the enemy is currently approaching on their side
        approaching_corridor = None
        min_opp_dist = 999
        opponents = self.get_opponents(game_state)
        for opp in opponents:
            opp_pos = self.shared_state.get_most_likely_pos(opp)
            if opp_pos is not None and not self.is_home_side(opp_pos):
                for z, ambush_pt in self.shared_state.corridor_ambush_points.items():
                    if ambush_pt:
                        d = self.get_maze_distance(opp_pos, ambush_pt)
                        if d < min_opp_dist:
                            min_opp_dist = d
                            approaching_corridor = z

        if approaching_corridor and min_opp_dist <= 6:
            ambush_spot = self.shared_state.corridor_ambush_points[approaching_corridor]
            if ambush_spot:
                action, _, _ = self.bfs_shortest_path_home(my_pos, [ambush_spot])
                if action in legal_home_actions:
                    return action

        def score_boundary(b):
            dists = [self.get_maze_distance(b, f) for f in food_defending] if food_defending else [0]
            food_score = min(dists) * 1.5 + (sum(dists) / len(dists)) if food_defending else 0.0

            tendency = self.shared_state.entrance_stats.get(b, 0)
            for other_b in boundaries:
                if abs(other_b[1] - b[1]) <= 2:
                    tendency += self.shared_state.entrance_stats.get(other_b, 0) * 0.5

            return food_score - (tendency * 6.0)

        sorted_boundaries = sorted(boundaries, key=score_boundary)
        top_patrol_points = sorted_boundaries[:2]
        target = top_patrol_points[self.patrol_index % len(top_patrol_points)]

        if self.get_maze_distance(my_pos, target) <= 1:
            self.patrol_index += 1
            target = top_patrol_points[self.patrol_index % len(top_patrol_points)]

        action, _, _ = self.bfs_shortest_path_home(my_pos, [target])
        if action in legal_home_actions:
            return action

        return random.choice(legal_home_actions)


# Link aliases for create_team backward compatibility
OffensiveReflexAgent = OffensiveTacticalAgent
DefensiveReflexAgent = DefensiveTacticalAgent

# A* and bounded local minimax.

from heapq import heappush, heappop
from functools import lru_cache
from time import perf_counter


class EnhancedOffensiveAgent(OffensiveTacticalAgent):
    """Keep original strategy, enhance only navigation and local safety."""
    USE_ASTAR = True
    USE_MINIMAX = True

    def choose_action(self, game_state):
        self._extra_deadline = perf_counter() + 0.15
        self._extra_state = game_state
        self._extra_position = game_state.get_agent_position(self.index)
        self._extra_ghosts = []
        for i in self.get_opponents(game_state):
            enemy = game_state.get_agent_state(i)
            p = enemy.get_position()
            if (p is not None and not enemy.is_pacman and enemy.scared_timer <= 2
                    and p == nearest_point(p)):
                self._extra_ghosts.append((p, enemy.scared_timer))
        self._extra_capsules = set(self.get_capsules(game_state))
        self._extra_goal = None
        self._extra_risk_cache = {}
        try:
            proposed = super().choose_action(game_state)
            if not self.USE_MINIMAX or perf_counter() >= self._extra_deadline:
                return proposed
            return self._extra_safety_check(game_state, proposed)
        finally:
            self._extra_state = None

    def _extra_risk(self, pos):
        """Nonnegative extra traversal cost from visible ghosts only."""
        if self.is_home_side(pos) or pos in self._extra_capsules:
            return 0.0
        if pos not in self._extra_risk_cache:
            penalties = (40.0, 18.0, 6.0, 2.0, 0.5)
            cost = 0.0
            for ghost, timer in self._extra_ghosts:
                d = int(self.get_maze_distance(pos, ghost))
                if d < len(penalties):
                    cost += penalties[d] * (0.5 if timer == 2 else 1.0)
            self._extra_risk_cache[pos] = cost
        return self._extra_risk_cache[pos]

    def bfs_shortest_path(self, start_pos, target_positions, forbidden_positions=None):
        """Use A* only for original danger-aware calls; otherwise keep BFS.
        Preserve original goals, forbidden cells and return signature.
        """
        if (self.USE_ASTAR and getattr(self, '_extra_state', None) is not None
                and forbidden_positions is not None and self._extra_ghosts
                and start_pos == self._extra_position
                and perf_counter() < self._extra_deadline):
            answer = self._extra_astar(start_pos, target_positions, forbidden_positions)
            if answer is not None:
                self._extra_goal = answer[2]
                return answer
        answer = super().bfs_shortest_path(start_pos, target_positions, forbidden_positions)
        if answer[0] is not None:
            self._extra_goal = answer[2]
        return answer

    def _extra_astar(self, start, targets, forbidden):
        """f = g + h, with exact relaxed maze distance as h."""
        if start is None or not targets:
            return None
        goals = set(targets)
        blocked = set(forbidden)
        if start in goals:
            return Directions.STOP, 0, start
        goals -= blocked
        if not goals:
            return None
        graph = self.shared_state.legal_neighbors
        legal = set(self._extra_state.get_legal_actions(self.index))
        def heuristic(p):
            return min(self.get_maze_distance(p, goal) for goal in goals)
        moves = ((Directions.NORTH, 0, 1), (Directions.SOUTH, 0, -1),
                 (Directions.EAST, 1, 0), (Directions.WEST, -1, 0))
        frontier = [(heuristic(start), 0.0, 0, start, '')]
        best = {start: 0.0}
        while frontier:
            if perf_counter() >= self._extra_deadline:
                return None
            _, cost, steps, p, first = heappop(frontier)
            if cost > best.get(p, float('inf')):
                continue
            if p in goals:
                return first, steps, p
            for action, dx, dy in moves:
                q = (p[0] + dx, p[1] + dy)
                if q not in graph.get(p, ()) or q in blocked:
                    continue
                if not first and action not in legal:
                    continue
                new_cost = cost + 1.0 + self._extra_risk(q)
                if not first:
                    new_cost += 0.25 * self.recent_positions.count(q)
                if new_cost < best.get(q, float('inf')):
                    best[q] = new_cost
                    heappush(frontier, (new_cost + heuristic(q), new_cost,
                                        steps + 1, q, first or action))
        return None

    def _extra_safety_check(self, state, proposed):
        """Veto a predicted forced capture only when another move survives.
        Reduced pursuit game, nearest visible ghost, three ghost replies.
        """
        p = self._extra_position
        if proposed == Directions.STOP or p not in self.shared_state.legal_neighbors:
            return proposed
        close = [g for g, t in self._extra_ghosts
                 if t == 0 and self.get_maze_distance(p, g) <= 5]
        if not close:
            return proposed
        me = state.get_agent_state(self.index)
        if self.check_seppuku_needed(p, self.get_dangerous_ghosts(state), me.num_carrying)[0]:
            return proposed
        ghost = min(close, key=lambda g: self.get_maze_distance(p, g))
        graph = self.shared_state.legal_neighbors
        caps = self._extra_capsules
        home = self.is_home_side
        @lru_cache(maxsize=None)
        def max_node(pos, g, depth):
            if home(pos) or pos in caps:
                return True
            if pos == g:
                return False
            if depth == 0:
                return True
            return any(min_node(q, g, depth) for q in [pos] + graph[pos])
        @lru_cache(maxsize=None)
        def min_node(pos, g, depth):
            if perf_counter() >= self._extra_deadline:
                raise TimeoutError
            if home(pos) or pos in caps:
                return True
            if pos == g:
                return False
            return all(max_node(pos, q, depth - 1)
                       for q in [g] + [v for v in graph[g] if not home(v)])
        options = {}
        for a in state.get_legal_actions(self.index):
            if a == Directions.STOP:
                continue
            dx, dy = Actions.direction_to_vector(a)
            q = (int(p[0] + dx), int(p[1] + dy))
            if q in graph:
                options[a] = q
        if proposed not in options:
            return proposed
        try:
            if min_node(options[proposed], ghost, 3):
                return proposed
            safe = [(a, q) for a, q in options.items() if min_node(q, ghost, 3)]
        except TimeoutError:
            return proposed
        if not safe:
            return proposed
        goal = self._extra_goal
        def rank(item):
            a, q = item
            progress = self.get_maze_distance(q, goal) if goal is not None else 0
            return progress + self._extra_risk(q) + 0.25 * self.recent_positions.count(q)
        return min(safe, key=rank)[0]


OriginalOffensiveTacticalAgent = OffensiveTacticalAgent
OffensiveTacticalAgent = EnhancedOffensiveAgent
OffensiveReflexAgent = EnhancedOffensiveAgent