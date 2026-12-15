from collections import Counter
import tqdm

# this is just for diffing, can be ignored out for performance
SORT_COLOR_SET = True
def format_sorted_set(x):
    if not isinstance(x, set):
        raise ValueError(f"Expected a set, got {type(x)}: {x}")
    if not x:
        return "set()"
    return "{" + ", ".join(repr(el) for el in sorted(x)) + "}"

class Neotrack:
    def __init__(self, color):
        self.color = color
        self.indices = []

    def __len__(self):
        return len(self.indices)

    def append(self, i):
        self.indices.append(i)

class _ColorProcessor:
    def __init__(self, df, config, section_name):
        self.input_df = df.copy()
        self.output_df = df.copy()
        self.next_id = df["id"].max() + 1
        self.config = config
        self.section_name = section_name

    def _handle_track(self, track_colors_series):
        track_indices = track_colors_series.index
        track_colors = track_colors_series.tolist()
        track_len = len(track_indices)
        prev_color = None
        neotracks = []
        for x in range(track_len):
            this_index = track_indices[x]
            # xmin included, xmax excluded, as per normal python convention
            xmin = max(x-self.config.trackcolor_window_length//2, 0)
            xmax = min(x+self.config.trackcolor_window_length//2, track_len)
            window_colors = track_colors[xmin:xmax]
            max_color, max_count = Counter(window_colors).most_common(1)[0]

            if prev_color is None or prev_color != max_color:
                neotracks.append(Neotrack(max_color))
            neotracks[-1].append(this_index)
            prev_color = max_color

        # roba che accumula neotracce troppo corte in una singola neotraccia ambigua
        i = 0
        # if input_track_id == 5: print("Early neotracks:", len(neotracks))
        while i < len(neotracks):
            if len(neotracks[i]) < self.config.neotrack_unambiguous_length:
                amb_indices = []
                amb_colors = set()
                while i < len(neotracks) and len(neotracks[i]) < self.config.neotrack_unambiguous_length:
                    amb_indices.extend(neotracks[i].indices)
                    amb_colors.add(neotracks[i].color)
                    i += 1
                self._writeout(amb_indices, amb_colors)
                # i has already been incremented at the end of the while
            else:
                self._writeout(neotracks[i].indices, {neotracks[i].color})
                i += 1

    def _writeout(self, indices, color):
        if SORT_COLOR_SET:
            color_str = format_sorted_set(color)
        else:
            color_str = str(color)
        self.output_df.loc[indices, ("id", "color")] = (self.next_id, color_str)
        self.next_id += 1

    def go(self, use_progressbar=True):
        grouped = self.input_df.groupby("id", sort=False)["color"]
        if use_progressbar:
            grouped = tqdm.tqdm(grouped, desc=f"step2-color for {self.section_name}")
        for _track_id, track_colors_series in grouped:
            self._handle_track(track_colors_series)
        return self.output_df

def go(df, config, section_name):
    return _ColorProcessor(df, config, section_name).go()
