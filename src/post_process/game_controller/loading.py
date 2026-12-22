from contextlib import closing
import yaml
import os
from tqdm import tqdm
import src.post_process.game_controller.fast_yaml as fast_yaml
import src.post_process.game_controller.messages as gc_messages

# CLoader requires libyaml but it's FAAAAAAST
class GCLoader(yaml.CLoader):
    pass

def basic_dict_constructor_factory(the_type):
    def f(loader, node):
        if isinstance(node, yaml.MappingNode):
            return dict(
                __type__=the_type,
                **loader.construct_mapping(node, deep=True),
            )
        elif isinstance(node, yaml.SequenceNode):
            return dict(
                __type__=the_type,
                content=loader.construct_sequence(node, deep=True),
            )
        else:
            return dict(
                __type__=the_type,
                value=loader.construct_scalar(node, deep=True),
            )
    return f

# metadata get nothing special
GCLoader.add_constructor("!metadata", basic_dict_constructor_factory("metadata"))

# monitor requests get nothing special - we don't really care about external monitors
GCLoader.add_constructor("!monitorRequest", basic_dict_constructor_factory("monitor_request"))

# this is important
def gc_return_constructor(loader, node):
    try:
        yaml_stuff = loader.construct_mapping(node, deep=True)
        decoded_data = gc_messages.GCReturnMessage_v4.from_base64(yaml_stuff["data"])
        yaml_stuff_without_data = {k:d for k,d in yaml_stuff.items() if k!="data"}
        return dict(
            __type__="status_message",
            **yaml_stuff_without_data,
            **decoded_data,
        )
    except gc_messages.SkippableGCMessage:
        return "__invalid__"
GCLoader.add_constructor("!statusMessage", gc_return_constructor)

# actions don't have binary data, and a check in the following code confirms that we don't really care about them either
GCLoader.add_constructor("!action", basic_dict_constructor_factory("action"))

# the game state doesn't need special handling either, yay!
GCLoader.add_constructor("!gameState", basic_dict_constructor_factory("game_state"))

# i'm not messing with timer states until i need them
GCLoader.add_constructor("!started", basic_dict_constructor_factory("started"))
GCLoader.add_constructor("!expire", basic_dict_constructor_factory("expire"))

# team messages are whatever, they're packed in a team-specific format so we can't read them anyway
GCLoader.add_constructor("!teamMessage", basic_dict_constructor_factory("team_message"))


class _BasicDictHandler:
    def __init__(self, the_type):
        self.the_type = the_type

    def __call__(self, value, node_kind):
        if node_kind == "mapping":
            value["__type__"] = self.the_type
            return value
        elif node_kind == "sequence":
            return {"__type__": self.the_type, "content": value}
        else:
            return {"__type__": self.the_type, "value": value}


def basic_dict_handler_factory(the_type):
    return _BasicDictHandler(the_type)

def gc_return_handler(value, node_kind):
    try:
        b64_data = value.pop("data")
        decoded_data = gc_messages.GCReturnMessage_v4.from_base64(b64_data)
        value["__type__"] = "status_message"
        value.update(decoded_data)
        return value
    except gc_messages.SkippableGCMessage:
        return "__invalid__"

GC_TAG_HANDLERS = {
    "!metadata": basic_dict_handler_factory("metadata"),
    "!monitorRequest": basic_dict_handler_factory("monitor_request"),
    "!statusMessage": gc_return_handler,
    "!action": basic_dict_handler_factory("action"),
    "!gameState": basic_dict_handler_factory("game_state"),
    "!started": basic_dict_handler_factory("started"),
    "!expire": basic_dict_handler_factory("expire"),
    "!teamMessage": basic_dict_handler_factory("team_message"),
}


def iterate_yaml_list_items(yaml_path, num_workers=None):
    with open(yaml_path, "rb") as f:
        assert f.read(2) == b"- ", "This assumes the top-level object of the yaml file is a list, won't work any other way"

    total_bytes = os.path.getsize(yaml_path)
    last_record_was_action = False
    last_pos = 0

    with tqdm(total=total_bytes, unit='B', unit_scale=True, unit_divisor=1024, desc="Parsing YAML") as pbar:
        def update_progress(pos):
            nonlocal last_pos
            if pos > last_pos:
                pbar.update(pos - last_pos)
                last_pos = pos

        gen = fast_yaml.iter_yaml_list_parallel(
            yaml_path,
            tag_handlers=GC_TAG_HANDLERS,
            progress_callback=update_progress,
            num_workers=num_workers,
        )
        with closing(gen):
            for item in gen:
                if item["entry"] == "end":
                    break
                elif item["entry"] != "__invalid__":
                    # check that every action record is followed by a game_state record.
                    # if so, we can safely avoid paying attention to actions to update the game state since it's always given in full.
                    assert (not last_record_was_action) or item["entry"]["__type__"] == "game_state"
                    last_record_was_action = item["entry"]["__type__"] == "action"
                    yield item
