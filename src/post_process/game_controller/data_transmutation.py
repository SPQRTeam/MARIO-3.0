import munch
import pandas as pd
from collections import defaultdict
from dataclasses import dataclass
import re

from src.post_process.game_controller.loading import iterate_yaml_list_items
import src.post_process.game_controller.gc_utils as gc_utils

INACTIVE_STATES = {"initial", "finished", "timeout"}
TEAM_KEYS = {
    "score": None,
    "players": {
        "penalty": None,
        "cautions": None,
    },
}
KEYS_TO_KEEP = {
    "stopped": None,
    "phase": None,
    "state": None,
    "setPlay": None,
    "kickingSide": None,
    "teams": {
        "home": TEAM_KEYS,
        "away": TEAM_KEYS,
    },
    "primaryTimer": {
        "remaining": None,
    }
}

@dataclass
class Benchwarmer:
    player_num: int
    team_num: int
    homeness: str

PATTERN = re.compile(r"teams_(home|away)_players_([0-9]+)_penalty")

class Section:
    def __init__(self, name, start_timestamp):
        self.name = name
        self.start_timestamp = munch.Munch(start_timestamp)
        self.phase = set()
        self.state_records = []
        self.players_collective_records = []
        self.players_individual_records = defaultdict(list)
        self.events_records = []
        self.penalties_records = []

    @staticmethod
    def conv(df):
        if df.empty:
            return df
        else:
            return df.astype({"gctime": int})

    def finalize(self):
        self.state_records = self.conv(pd.DataFrame(self.state_records))
        self.players_collective_records = self.conv(pd.DataFrame(self.players_collective_records))
        for key in self.players_individual_records.keys():
            self.players_individual_records[key] = self.conv(pd.DataFrame(self.players_individual_records[key]))
        self.events_records = self.conv(pd.DataFrame(self.events_records))
        self.penalties_records = self.conv(pd.DataFrame(self.penalties_records))
        if len(self.phase) == 1:
            self.phase = self.phase.pop()
        else:
            print(f"Section {self.name} doesn't have a definite phase, this log must be funky!")
            print(f"The detected phases are: {self.phase}")
            self.phase = None




"""
This is the entry point.
"""
class DataTransmuter:
    def __init__(self, gc_log_path, section_prefix):
        self.gc_log_path = gc_log_path
        self.section_prefix = section_prefix
        self.current_section = None
        self.next_section_number = 0
        self.results = defaultdict(dict)
        self.metadata = None
        self.gameinfo = None
        self.homeness = dict()

    # eliminate players outside the game
    def prune_benchwarmers(self):
        # find them
        benchwarmers = []
        for key, _ in self.current_section.state_records.items():
            m = re.match(PATTERN, key)
            if m and (self.current_section.state_records[key] == "substitute").all():
                h = m.group(1)
                n = int(m.group(2))
                benchwarmers.append(Benchwarmer(n, self.gameinfo.teams[h].number, h))

        # delete from state
        to_drop = tuple(f"teams_{b.homeness}_players_{b.player_num}" for b in benchwarmers)
        for key, _ in self.current_section.state_records.items():
            if key.startswith(to_drop):
                self.current_section.state_records = self.current_section.state_records.drop(key, axis=1)

        # delete from collective players
        to_drop = [(b.player_num, b.team_num) for b in benchwarmers]
        df = self.current_section.players_collective_records  # only to shorten the name in the upcoming op
        if not df.empty:
            self.current_section.players_collective_records = df[~df.set_index(['player', 'team']).index.isin(to_drop)]

        # delete from individual players
        to_drop = {(b.player_num, b.team_num) for b in benchwarmers}
        for pt in to_drop:
            self.current_section.players_individual_records.pop(pt, None)

    def on_section_start(self, item):
        # it's important to reinitialize and NOT clear in-place, or the results may be affected!
        section_name = self.section_prefix + str(self.next_section_number)
        self.current_section = Section(section_name, item["timestamp"])
        self.next_section_number += 1

    def on_section_end(self):
        self.current_section.finalize()
        self.prune_benchwarmers()
        self.results[self.current_section.name] = self.current_section
        # it's important to reinitialize and NOT clear in-place, or the results may be affected!
        self.current_section = None

    def on_metadata(self, item):
        assert not self.metadata, "Expect one metadata per game"
        self.metadata = munch.munchify(item["entry"])
        self.gameinfo = self.metadata.params.game
        self.homeness[self.gameinfo.teams.home.number] = "home"
        self.homeness[self.gameinfo.teams.away.number] = "away"

    def on_game_state(self, item):
        # NOTE: if secsremaining is needed again, it can be found here, under the key primaryTimer->remaining->[0].
        #       maybe a constructor for !started will be required?
        entry = item["entry"]
        csvable = {
            "gctime": gc_utils.timestamp_diff_ms(item["timestamp"], self.current_section.start_timestamp),
        }
        filtered_state = gc_utils.filter_dict_recursive(entry, KEYS_TO_KEEP)
        filtered_state = gc_utils.flatten_dict_recursive(filtered_state)
        csvable.update(filtered_state)
        self.current_section.state_records.append(csvable)
        self.current_section.phase.add(entry["phase"])

    def on_status_message(self, item):
        assert self.metadata, "Status messages need homeness"
        entry = item["entry"]
        team_num = entry["team_num"]
        # it's possible that robots of other teams randomly connected to the GC and sent irrelevant stuff, ignore them
        my_homeness = self.homeness.get(team_num)
        if my_homeness is None:
            return
        player_num = entry["player_num"]
        # get the game state as the latest one encountered in this section (the log is sequential)
        game_state = self.current_section.state_records[-1]
        gs_state = game_state["state"]
        gs_stopped = game_state["stopped"]
        pose = entry["pose"]
        ball = entry["ball"]
        # can't automatize so much because of legacy column names, luckily these rows are not as big as the game state's
        individual_csvable = {
            "gctime": gc_utils.timestamp_diff_ms(item["timestamp"], self.current_section.start_timestamp),
            "playing": gs_state == "playing" and not gs_stopped,
            "x": pose["x"],
            "y": pose["y"],
            "theta": pose["theta"],
            "ballx": ball["x"],
            "bally": ball["y"],
            "ballage": entry["ball_age"],
            "fallen": entry["fallen"],
            "penalized": game_state[f"teams_{my_homeness}_players_{player_num}_penalty"] != "noPenalty",
            "gamestate": gs_state,
            "gamestopped": gs_stopped,
            "setplay": game_state["setPlay"],
            "secsremaining": game_state["primaryTimer_remaining_0"],
        }
        self.current_section.players_individual_records[(player_num, team_num)].append(individual_csvable)
        full_csvable = {
            "player": player_num,
            "team": team_num,
        }
        full_csvable.update(individual_csvable)
        self.current_section.players_collective_records.append(full_csvable)

    def on_action(self, item):
        # strutture che voglio: eventi (tutti ma dati limitati), penalty (include anche il tipo), ...
        action = item["entry"]["action"]
        action_type = action["type"]
        if action_type == "goal":
            self.current_section.events_records.append({
                "gctime": gc_utils.timestamp_diff_ms(item["timestamp"], self.current_section.start_timestamp),
                "event": "goal",
                "team": self.gameinfo.teams[action["args"]["side"]].number,
                "player": "",
            })
        elif action_type == "penalize":
            args = action["args"]
            team_num = self.gameinfo.teams[args["side"]].number
            gctime = gc_utils.timestamp_diff_ms(item["timestamp"], self.current_section.start_timestamp)
            self.current_section.events_records.append({
                "gctime": gctime,
                "event": "penalizedRobot",
                "team": team_num,
                "player": args["player"],
            })
            self.current_section.penalties_records.append({
                "gctime": gctime,
                "penalty": args["call"],
                "team": team_num,
                "player": args["player"],
                # TODO mettere la duration sarebbe carino, anche se al momento non ho in mente un'utilità pratica
            })
        elif action_type == "startSetPlay":
            args = action["args"]
            self.current_section.events_records.append({
                "gctime": gc_utils.timestamp_diff_ms(item["timestamp"], self.current_section.start_timestamp),
                "event": args["setPlay"],
                "team": self.gameinfo.teams[args["side"]].number,
                "player": "",
            })
        # types that exist but I don't want in the report for the LLM: unpenalize, finishHalf, waitForSetPlay, freeSetPlay, finishSetPlay, teamMessage, substitute, stopPlay
        # some of them are interesting for other reasons, they're just not "events"



    def stir(self):
        if self.results:
            raise ValueError("Can only be used once.")

        for item in iterate_yaml_list_items(self.gc_log_path):
            itemtype = item["entry"]["__type__"]

            if itemtype == "metadata":
                self.on_metadata(item)

            if itemtype == "game_state":
                state = item["entry"]["state"]
                # section start
                if state not in INACTIVE_STATES and self.current_section is None:
                    self.on_section_start(item)
                # section end
                elif state in INACTIVE_STATES and self.current_section is not None:
                    self.on_section_end()

                # process section
                if self.current_section is not None:
                    self.on_game_state(item)

            elif itemtype == "status_message":
                # only work if inside a section
                if self.current_section is not None:
                    self.on_status_message(item)

            elif itemtype == "action":
                if self.current_section is not None:
                    self.on_action(item)

        # end current section if we reach EOF and it's still wasn't closed (e.g. GC closed incorrectly, or ref clicked stop instead of finish)
        if self.current_section is not None:
            self.on_section_end()

        return self.metadata, self.results
