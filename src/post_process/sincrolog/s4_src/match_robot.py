from collections import namedtuple
import logging
import math

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist

Candidate = namedtuple('Candidate', ['cost', 'robot_key', 'mario_id', 'distance'])

logger = logging.getLogger(__name__)
blabbing_logger = logging.getLogger(__name__ + "BLAH")


def get_gc_robot_color(team, player, team_map):
    """
    Determine the color of a GC robot based on team and player using the config.

    Args:
        team: Team number
        player: Player number

    Returns:
        str: robot color
    """
    # Check if it's the goalkeeper (assuming player 1 = goalkeeper)
    is_goalkeeper = (player == 1)

    if team == team_map.home:
        if is_goalkeeper:
            return team_map.home_goalkeeper_color
        else:
            return team_map.home_color
    elif team == team_map.away:
        if is_goalkeeper:
            return team_map.away_goalkeeper_color
        else:
            return team_map.away_color
    else:
        blabbing_logger.info(f"[COLOR] Unknown team {team}")
        return 'unknown'


def calculate_assignment_cost(mario_traj_t, mario_traj_xy, gc_traj_t, gc_traj_xy, current_time, current_distance, s_config):
    total_cost = current_distance * s_config.current_distance_weight

    if len(mario_traj_t) > 0 and len(gc_traj_t) > 0:
        sampled_t = mario_traj_t[::s_config.future_sample_rate]
        sampled_xy = mario_traj_xy[::s_config.future_sample_rate]

        gc_idx = np.searchsorted(gc_traj_t, sampled_t, side='right') - 1
        valid = gc_idx >= 0
        if np.any(valid):
            _diff = gc_traj_xy[gc_idx[valid]] - sampled_xy[valid]
            distances = np.hypot(_diff[:, 0], _diff[:, 1])
            weights = np.maximum(
                0.1,
                1.0 - ((sampled_t[valid] - current_time) / s_config.future_analysis_window_ms),
            )
            # weighted average of future distances (weighted w/ decay)
            total_cost += float(np.sum(distances * weights)) / (1 + len(distances))

    return total_cost


def setup_logger(paths, level):
    if isinstance(level, str):
        level = getattr(logging, level.upper())

    for handler in list(logger.handlers):
        logger.removeHandler(handler)
        handler.close()

    logger.setLevel(level)
    logger.propagate = False
    if level <= logging.INFO:
        file_handler = logging.FileHandler(paths.sincrolog_output_dir / 'match_robot_log.txt', mode='w')
        file_handler.setLevel(level)
        formatter = logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s')
        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)
    blabbing_logger.info(logger.handlers)


def _frame_to_mmss(frame):
    secs = frame // 30
    return f"{secs // 60}:{secs % 60}"


class RobotMatcher:
    """Stateful matcher associating GameController robots with MARIO tracks across frames."""

    def __init__(
        self,
        gc_data,
        mario_data,
        team_map,
        config,
    ):
        # virtually static
        self.gc_data = gc_data
        self.mario_data = mario_data
        self.team_map = team_map
        self.config = config  # required at least for vision_config
        self.s_config = config.robot_config.sincrolog

        # Persistent cross-frame state
        self._calculate_assignments_at_start_of_play()  # initializes self.assignments and self.gc_only
        self.loss_times = {}
        self.last_associated_mario_pos = {
            robot_key: mario_data.get_pos_at(mario_id, 0)
            for robot_key, mario_id in self.assignments.items()
        }
        self.association_frame_count = {}
        self.gc_flipped_state = {}
        self.break_events = []


    def _calculate_assignments_at_start_of_play(self, time=0):
        # Usa il dataset corretto per le assegnazioni
        gc_on_field = list(self.gc_data.state_at(time).active.values())

        mario_robots_by_id = {}
        for frame in self.mario_data.iter_frames():
            if time - 100 <= frame.timestamp <= time + 2000:
                mario_robots_by_id.update(frame.robots)
        mario_robots = [mario_robots_by_id[mario_id] for mario_id in sorted(mario_robots_by_id.keys())]

        self.assignments = {}
        self.gc_only = set()

        if gc_on_field and mario_robots:
            # LOGICA HUNGARIAN
            gc_positions = np.array([(r.x, r.y) for r in gc_on_field])
            mario_positions = np.array([(r.x, r.y) for r in mario_robots])
            distance_matrix = cdist(gc_positions, mario_positions)

            row_ind, col_ind = linear_sum_assignment(distance_matrix)

            assigned_gc_indices = set()

            for r, c in zip(row_ind, col_ind):
                if distance_matrix[r, c] < self.s_config.distance_threshold_initial:
                    gc_robot = gc_on_field[r]
                    mario_robot = mario_robots[c]
                    self.assignments[gc_robot.key] = mario_robot.id
                    assigned_gc_indices.add(r)

            unassigned_gc_indices = set(range(len(gc_on_field))) - assigned_gc_indices
            for r_idx in unassigned_gc_indices:
                self.gc_only.add(gc_on_field[r_idx].key)
        else:
            self.gc_only = {r.key for r in gc_on_field}


    def _update_gc_flipped_state(self, gc_state, mario_frame):
        flip_threshold = self.s_config.flip_dist_threshold
        unassigned_robots = None  # lazily computed only if needed

        for robot_key, gc_robot in gc_state.robots.items():
            if gc_robot.penalized:
                # Case 1: robot is penalized
                # penalized robots usually reset their localization, so they aren't flipped anymore
                self.gc_flipped_state[robot_key] = False
                self.last_associated_mario_pos.pop(robot_key, None)
                continue

            associated_mario_id = self.assignments.get(robot_key, None)
            is_flipped = self.gc_flipped_state.get(robot_key, False)

            if associated_mario_id is not None:
                # Case 2: robot has an assigned MARIO
                # this one's easy: is the MARIO-position is close to the
                # flipped GC-position then it flips,
                # once it returns to normal it's no longer flipped
                mario_robot = mario_frame.robots.get(associated_mario_id, None)
                if mario_robot is not None:
                    dist = math.hypot(gc_robot.x - mario_robot.x, gc_robot.y - mario_robot.y)
                    dist_flipped = math.hypot(-gc_robot.x - mario_robot.x, -gc_robot.y - mario_robot.y)
                    if dist > flip_threshold and dist_flipped < flip_threshold:
                        is_flipped = True
                    elif dist < flip_threshold:
                        is_flipped = False
            else:
                # Case 3: robot does NOT have an assigned MARIO (but has a last_mario_pos)
                # this is a little more complicated: the idea is that we look at the MARIO-robots
                # this GC-robot *could* associate with in both the normal and flipped cases,
                # then if normal has no good candidates but flipped has some we flip,
                # while if the normal has a good canddidate it unflips
                last_mario_pos = self.last_associated_mario_pos.get(robot_key, None)
                if last_mario_pos is None or np.isscalar(last_mario_pos) or len(last_mario_pos) != 2:
                    continue

                if unassigned_robots is None:
                    assigned_ids = set(self.assignments.values())
                    unassigned_robots = mario_frame.unassigned_robots(assigned_ids)

                if unassigned_robots:
                    min_dist_normal = float('inf')
                    min_dist_flipped = float('inf')
                    found_candidate = False

                    for mario_robot in unassigned_robots:
                        if math.hypot(mario_robot.x - last_mario_pos[0], mario_robot.y - last_mario_pos[1]) < self.s_config.max_search_radius:
                            found_candidate = True
                            dist_normal = math.hypot(mario_robot.x - gc_robot.x, mario_robot.y - gc_robot.y)
                            if dist_normal < min_dist_normal:
                                min_dist_normal = dist_normal
                            dist_flipped = math.hypot(mario_robot.x + gc_robot.x, mario_robot.y + gc_robot.y)
                            if dist_flipped < min_dist_flipped:
                                min_dist_flipped = dist_flipped

                    if found_candidate:
                        if min_dist_normal > flip_threshold and min_dist_flipped < flip_threshold * 1.5:
                            is_flipped = True
                        elif min_dist_normal < flip_threshold:
                            is_flipped = False

            self.gc_flipped_state[robot_key] = is_flipped


    def calc_dist(self, mario_robot, gc_robot):
        if mario_robot is None:
            return float('inf')
        if self.gc_flipped_state[gc_robot.key]:
            gc_x = -gc_robot.x
            gc_y = -gc_robot.y
        else:
            gc_x = gc_robot.x
            gc_y = gc_robot.y
        return math.hypot(gc_x - mario_robot.x, gc_y - mario_robot.y)


    def _break_stale_assignments(self, gc_state, mario_frame):
        for robot_key, mario_id in list(self.assignments.items()):  # note to self, the call to list() is necessary b/c the loop mutates assignments
            # prep
            gc_robot = gc_state.robots.get(robot_key, None)
            if gc_robot is None:
                continue
            mario_robot = mario_frame.robots.get(mario_id, None)
            distance = self.calc_dist(mario_robot, gc_robot)

            # valid reasons for breakinga t the moment are:
            # * GC-robot gets penalised: we stop considering it as it's taken off the field
            # * MARIO-robot disappears for a considerable amount of time: likely that trace is finished,
            #   and even if it's not it may not be worth it to hang on to it
            # * GC-robot is far away from MARIO-robot and has a better candidate:
            #   it unfortunately can happen that a MARIO-trace passes from one robot to another,
            #   so this is a necessary dent into the priciple of permanent associations.

            # Passing the true gc position even when flipped *should* be intended. But I'll admit I'm not perfectly confident about this memory.
            break_due_to_distance = (
                distance > self.s_config.distance_break_threshold_max
                and mario_frame.min_robot_distance(gc_robot.x, gc_robot.y, distance) < distance * self.s_config.distance_better_factor
            )
            if break_due_to_distance:
                self.break_events.append({
                    'timestamp_ms': mario_frame.timestamp,
                    'frame_n': mario_frame.frame,
                    'team': robot_key[0],
                    'player': robot_key[1],
                    'mario_id': mario_id,
                })

            if (
                break_due_to_distance
                or gc_robot.penalized
                or (mario_robot is None and self.mario_data.is_id_lost(mario_id, mario_frame.timestamp))
            ):
                self.assignments.pop(robot_key)
                if not gc_robot.penalized:
                    self.gc_only.add(robot_key)
                    self.loss_times[robot_key] = mario_frame.timestamp


    def _update_reentered_robots(self, gc_state, mario_frame):
        for robot_key in gc_state.active:
            if robot_key not in self.assignments and robot_key not in self.gc_only:
                self.gc_only.add(robot_key)
                self.loss_times[robot_key] = mario_frame.timestamp


    def _compute_candidates(self, robots_to_assign, gc_state, mario_frame, available_mario_robots):
        current_time = mario_frame.timestamp
        trajectory_window_ms = self.s_config.future_analysis_window_ms
        all_candidates = []

        for robot_key in robots_to_assign:
            gc_robot = gc_state.active[robot_key]
            logger.debug("    Computing candidates for %s", robot_key)

            if self.gc_flipped_state.get(robot_key, False):
                gc_x_for_search = -gc_robot.x
                gc_y_for_search = -gc_robot.y
            else:
                gc_x_for_search = gc_robot.x
                gc_y_for_search = gc_robot.y

            time_since_loss = current_time - self.loss_times.get(robot_key, current_time)
            search_radius = max(
                self.s_config.max_robot_speed,
                min(
                    self.s_config.max_robot_speed + self.s_config.max_robot_speed * time_since_loss,
                    self.s_config.max_search_radius,
                ),
            )

            gc_robot_color = get_gc_robot_color(robot_key[0], robot_key[1], self.team_map)
            gc_color_same = self.config.vision_config.equivalent_colors(gc_robot_color)

            logger.debug("    GC robot color: %s", gc_robot_color)
            logger.debug("    GC color equivalents: %s", gc_color_same)
            logger.debug("    Available MARIO robots: %d", len(available_mario_robots))

            gc_traj_t = None
            gc_traj_xy = None

            for mario_robot in available_mario_robots:
                mario_color_same = self.mario_data.equivalent_colors[mario_robot.id]
                logger.debug("    Checking MARIO ID %s:", mario_robot.id)
                logger.debug("        MARIO colors: %s", self.mario_data.colors[mario_robot.id])
                logger.debug("        MARIO color equivalents: %s", mario_color_same)
                if gc_color_same.isdisjoint(mario_color_same):
                    logger.debug("        REJECTED for color mismatch")
                    continue
                logger.debug("        ACCEPTED for color match")

                distance = math.hypot(gc_x_for_search - mario_robot.x, gc_y_for_search - mario_robot.y)
                if distance <= search_radius:
                    if gc_traj_t is None:
                        gc_traj_t, gc_traj_xy = self.gc_data.get_future_trajectory(robot_key, current_time, trajectory_window_ms)
                    mario_traj_t, mario_traj_xy = self.mario_data.get_future_trajectory(mario_robot.id, current_time, trajectory_window_ms)
                    cost = calculate_assignment_cost(
                        mario_traj_t, mario_traj_xy, gc_traj_t, gc_traj_xy, current_time, distance, self.s_config
                    )
                    logger.debug("        CANDIDATE: distance=%.1f, cost=%.1f", distance, cost)
                    all_candidates.append(Candidate(cost, robot_key, mario_robot.id, distance))

        return all_candidates


    def _assign_with_hungarian(self, all_candidates):
        if not all_candidates:
            return
        unassigned_gc_keys = sorted({candidate.robot_key for candidate in all_candidates})
        available_mario_ids_list = sorted({candidate.mario_id for candidate in all_candidates})
        if not unassigned_gc_keys or not available_mario_ids_list:
            return

        gc_index_backmap = {key: i for i, key in enumerate(unassigned_gc_keys)}
        mario_index_backmap = {mario_id: i for i, mario_id in enumerate(available_mario_ids_list)}
        cost_matrix = np.full((len(unassigned_gc_keys), len(available_mario_ids_list)), 100000)

        for candidate in all_candidates:
            if candidate.cost <= self.s_config.max_assignment_cost:
                gc_idx = gc_index_backmap[candidate.robot_key]
                mario_idx = mario_index_backmap[candidate.mario_id]
                cost_matrix[gc_idx, mario_idx] = candidate.cost

        if not np.any(np.isfinite(cost_matrix)):
            return

        row_ind, col_ind = linear_sum_assignment(cost_matrix)
        assigned_mario_ids = set(self.assignments.values())

        for r, c in zip(row_ind, col_ind):
            cost = cost_matrix[r, c]
            if cost <= self.s_config.max_assignment_cost:
                robot_key = unassigned_gc_keys[r]
                mario_id = available_mario_ids_list[c]
                assert mario_id not in assigned_mario_ids  # by construction
                self.assignments[robot_key] = mario_id
                assigned_mario_ids.add(mario_id)
                self.gc_only.discard(robot_key)
                self.loss_times.pop(robot_key, None)


    def _update_last_mario_pos(self, gc_state, mario_frame):
        for robot_key in gc_state.robots:
            associated_mario_id = self.assignments.get(robot_key, None)
            if associated_mario_id is not None:
                self.association_frame_count[robot_key] = self.association_frame_count.get(robot_key, 0) + 1
                mario_robot = mario_frame.robots.get(associated_mario_id, None)
                if mario_robot is not None:  # it's possible for a track to disappear and reappear after a short while without breaking assignment
                    self.last_associated_mario_pos[robot_key] = (mario_robot.x, mario_robot.y)
            else:
                self.association_frame_count[robot_key] = 0


    def update(self, gc_state, mario_frame):
        # update the flipping status of the robots
        self._update_gc_flipped_state(gc_state, mario_frame)

        # break assignments where one of the two parts is missing
        # or a tracking error caused the two parts to diverge
        self._break_stale_assignments(gc_state, mario_frame)

        # handle robots that have just returned to active play
        self._update_reentered_robots(gc_state, mario_frame)

        # figure out which GC-robots are in need of an assignment:
        # all the active (non-penalized) robots that are marked as
        # "gc_only" (i.e. don't have an associated MARIO-robot)
        robots_to_assign = [key for key in self.gc_only if key in gc_state.active]

        # now for the main course: construct the costs matrix and solve the linear sum assignment
        all_candidates = None
        if robots_to_assign and mario_frame.robots:
            available_mario_robots = mario_frame.unassigned_robots(set(self.assignments.values()))
            all_candidates = self._compute_candidates(robots_to_assign, gc_state, mario_frame, available_mario_robots)
            self._assign_with_hungarian(all_candidates)

        # update the last associated mario position for each GC-robot (that has an association)
        self._update_last_mario_pos(gc_state, mario_frame)
    
        logger.info(
            """
            FRAME %s\t(time %s)
            robots_to_assign %s
            mario_robots\n%s
            gc_state_active\n%s
            gc_only %s
            candidates %s
            current_assignments %s
            break_events %s
            """,
            mario_frame.frame,
            _frame_to_mmss(mario_frame.frame),
            robots_to_assign,
            mario_frame,
            gc_state.active,
            self.gc_only,
            all_candidates,
            self.assignments,
            self.break_events,
        )
