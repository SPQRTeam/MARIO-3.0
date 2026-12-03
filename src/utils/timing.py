import pandas as pd

def get_gc_state_at_time(gc_df, time, future_offset=500):
    valid_messages = gc_df[gc_df.gametime <= time + future_offset]
    latest_states = valid_messages.groupby(['team', 'player']).last().reset_index()
    return latest_states

def get_gc_state_at_time_VECTOR(
    gc_df,
    query_df,
    time_col='timestamp_ms',
    team_col='team',
    player_col='player',
    future_offset=500,
):
    out_cols = ['team', 'player'] + [c for c in gc_df.columns if c not in ('team', 'player')]
    gc = gc_df.dropna(subset=['gametime', 'team', 'player'])

    if query_df.empty or gc.empty:
        return pd.DataFrame(index=query_df.index, columns=out_cols)

    query = pd.DataFrame({
        '__orig_order': range(len(query_df)),
        '__t': query_df[time_col].reset_index(drop=True).astype('float64') + future_offset,
        'team': query_df[team_col].reset_index(drop=True),
        'player': query_df[player_col].reset_index(drop=True),
    })

    gc_sorted = (
        gc[out_cols]
        .assign(__t=gc['gametime'].astype('float64'))
        .sort_values('__t', kind='mergesort')
        .drop_duplicates(subset=['__t', 'team', 'player'], keep='last')
    )

    valid_mask = query[['__t', 'team', 'player']].notna().all(axis=1)
    merged = pd.merge_asof(
        query[valid_mask].sort_values('__t', kind='mergesort'),
        gc_sorted,
        on='__t',
        by=['team', 'player'],
        direction='backward',
    )

    result = (
        merged.set_index('__orig_order')
        .reindex(range(len(query_df)))
        .drop(columns=['__t'])
    )
    result.index = query_df.index
    return result

def get_mario_state_at_time(mario_df, time, tolerance=0):
    return mario_df[(mario_df.gametime >= time - tolerance) & (mario_df.gametime <= time + tolerance)]
