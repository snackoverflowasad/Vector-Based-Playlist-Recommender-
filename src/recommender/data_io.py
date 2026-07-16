from __future__ import annotations
from io import StringIO
import re
from typing import Iterable
import pandas as pd

PLAYLIST_SPLIT_PATTERN = re.compile(r"[\s,;|]+")
INTEGER_TOKEN_PATTERN = re.compile(r"^\d+$")

def _decode_uploaded_file(uploaded_file) -> str:
    return uploaded_file.getvalue().decode("utf-8", errors="ignore")

def _split_tokens(value: str) -> list[str]:
    return [token for token in PLAYLIST_SPLIT_PATTERN.split(value.strip()) if token]

def load_playlists(uploaded_file) -> list[list[str]]:
    text = _decode_uploaded_file(uploaded_file)
    file_name = uploaded_file.name.lower()

    if file_name.endswith(".txt"):
        playlists: list[list[str]] = []
        detected_playlists: list[list[str]] = []
        for line in text.splitlines():
            tokens = _split_tokens(line)
            if len(tokens) > 1:
                detected_playlists.append(tokens)

        while detected_playlists and not _looks_like_playlist_row(detected_playlists[0]):
            detected_playlists.pop(0)

        return detected_playlists

    data_frame = pd.read_csv(StringIO(text))
    
    song_name_col = None
    singer_col = None
    for col in data_frame.columns:
        col_lower = col.lower()
        if col_lower in ['track name', 'song name', 'song_name', 'title']:
            song_name_col = col
        elif col_lower in ['artist name(s)', 'artist name', 'artist', 'singer', 'artists']:
            singer_col = col

    if song_name_col and singer_col:
        playlists = []
        for index, row in data_frame.iterrows():
            song_id = str(index + 1)
            song_name = str(row[song_name_col]).strip()
            singer = str(row[singer_col]).strip()
            if song_name and singer:
                playlists.append([song_id, song_name, singer])
        return playlists

    playlists = []
    if len(data_frame.columns) == 1:
        for value in data_frame.iloc[:, 0].dropna():
            tokens = _split_tokens(str(value))
            if len(tokens) > 1:
                playlists.append(tokens)
        return playlists

    for _, row in data_frame.iterrows():
        tokens = [str(value).strip() for value in row.tolist() if pd.notna(value) and str(value).strip()]
        if len(tokens) > 1:
            playlists.append(tokens)
        elif len(tokens) == 1:
            split_tokens = _split_tokens(tokens[0])
            if len(split_tokens) > 1:
                playlists.append(split_tokens)

    return playlists


def _looks_like_playlist_row(tokens: Iterable[str]) -> bool:
    tokens = list(tokens)
    if len(tokens) < 2:
        return False

    matching_tokens = 0
    for token in tokens:
        token_text = str(token).strip()
        if not token_text:
            continue
        if INTEGER_TOKEN_PATTERN.match(token_text):
            matching_tokens += 1
            continue
        if ":" in token_text or "spotify" in token_text.lower():
            matching_tokens += 1

    return matching_tokens >= max(2, int(len(tokens) * 0.7))


def build_serial_playlist_data(playlists: list[list[str]]) -> tuple[list[list[str]], pd.DataFrame]:
    is_spotify_format = False
    if playlists and len(playlists[0]) == 3:
            is_spotify_format = True

    if is_spotify_format:
        serial_playlists = playlists
        
        song_ids = [p[0] for p in playlists]
        song_names = [p[1] for p in playlists]
        singers = [p[2] for p in playlists]
        
        song_map = pd.DataFrame(
            {
                "song_id": song_ids,
                "song_name": song_names,
                "singer": singers,
            }
        ).set_index("song_id")
        return serial_playlists, song_map

    unique_tokens = sorted({token for playlist in playlists for token in playlist})
    token_to_song_id = {token: str(index + 1) for index, token in enumerate(unique_tokens)}

    serial_playlists = [[token_to_song_id[token] for token in playlist] for playlist in playlists]
    song_map = pd.DataFrame(
        {
            "song_id": [token_to_song_id[token] for token in unique_tokens],
            "song_name": unique_tokens,
            "singer": "Unknown",
        }
    ).set_index("song_id")
    return serial_playlists, song_map

