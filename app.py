from __future__ import annotations
import pandas as pd
import streamlit as st
from src.recommender import SongRecommender, load_playlists
from src.recommender.data_io import build_serial_playlist_data

st.set_page_config(
    page_title="Dynamic Song Recommender",
    layout="wide",
)

def _empty_state() -> None:
    st.title("Dynamic Recommendation System")
    st.markdown(
        "Upload a playlist file to train a collaborative recommender with serial song ids."
    )
    st.info("Supported uploads: .txt or .csv")


def _build_preview_frames(playlists: list[list[str]], song_map: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    playlist_preview = pd.DataFrame(
        {
            "playlist_no": list(range(1, len(playlists) + 1)),
            "num_songs": [len(playlist) for playlist in playlists],
            "sample_songs": [", ".join(playlist[:8]) for playlist in playlists],
        }
    )
    return playlist_preview.head(10), song_map.reset_index().head(20)


def _lookup_song_name(song_map: pd.DataFrame | None, song_id: str) -> str | None:
    if song_map is None or song_id not in song_map.index:
        return None

    song_name = song_map.loc[song_id, "song_name"]
    if isinstance(song_name, pd.Series):
        song_name = song_name.iloc[0]
    return str(song_name)

def _build_recommender() -> None:
    playlists_file = st.session_state.get("playlists_file")

    if playlists_file is None:
        st.warning("Upload a playlist file first.")
        return

    playlists = load_playlists(playlists_file)
    if not playlists:
        st.error("No valid playlists were found in the uploaded file.")
        return

    serial_playlists, song_map = build_serial_playlist_data(playlists)

    with st.spinner("Training recommendation model..."):
        recommender = SongRecommender.train(
            playlists=serial_playlists,
            vector_size=int(st.session_state["vector_size"]),
            window=int(st.session_state["window"]),
            min_count=int(st.session_state["min_count"]),
        )

    st.session_state["recommender"] = recommender
    st.session_state["playlist_count"] = len(playlists)
    st.session_state["song_count"] = len(recommender.available_song_ids())
    st.session_state["song_map"] = song_map
    st.success("Model trained successfully.")

with st.sidebar:
    st.header("Inputs")
    st.file_uploader(
        "Playlist file (.txt or .csv)",
        type=["txt", "csv"],
        key="playlists_file",
    )
    st.subheader("Model Settings")
    st.session_state["vector_size"] = st.slider("Vector size", 16, 128, 32, 8)
    st.session_state["window"] = st.slider("Window", 5, 50, 20, 1)
    st.session_state["min_count"] = st.slider("Min count", 1, 5, 1, 1)
    build_clicked = st.button("Build model", use_container_width=True)

if build_clicked:
    _build_recommender()

recommender = st.session_state.get("recommender")
playlists_file = st.session_state.get("playlists_file")
preview_playlists = load_playlists(playlists_file) if playlists_file is not None else []

if preview_playlists:
    _, preview_song_map = build_serial_playlist_data(preview_playlists)

    st.title("Dynamic Recommendation System")
    st.subheader("Data Preview")
    
    if "singer" in preview_song_map.columns and (preview_song_map["singer"] != "Unknown").any():
        st.caption("Cleaned Spotify Playlist Data (Narrowed to Serial ID, Song Name, and Singer)")
        st.dataframe(preview_song_map.reset_index()[["song_id", "song_name", "singer"]].head(50), use_container_width=True, hide_index=True)
    else:
        playlist_preview_frame, song_preview_frame = _build_preview_frames(preview_playlists, preview_song_map)
        preview_left, preview_right = st.columns(2)

        with preview_left:
            st.caption("First playlists from the uploaded file")
            st.dataframe(playlist_preview_frame, use_container_width=True, hide_index=True)

        with preview_right:
            st.caption("Generated song_id to song_name mapping")
            st.dataframe(song_preview_frame, use_container_width=True, hide_index=True)

if recommender is None:
    if playlists_file is None:
        _empty_state()
    elif preview_playlists:
        st.info("Review the data preview above, then click Build model in the sidebar to train recommendations.")
    else:
        st.warning("No valid playlists were found in the uploaded file.")
else:
    col_left, col_right = st.columns([2, 1])

    with col_right:
        st.metric("Playlists", st.session_state.get("playlist_count", 0))
        st.metric("Songs in model", st.session_state.get("song_count", 0))
        song_map = st.session_state.get("song_map")
        if song_map is not None:
            st.caption("song_id mapping is generated from your uploaded playlist tokens.")

    with col_left:
        song_id = st.text_input("Enter song_id", value=recommender.available_song_ids()[0])
        topn = st.slider("How many recommendations?", 3, 20, 5, 1)
        song_map = st.session_state.get("song_map")
        selected_song_name = _lookup_song_name(song_map, song_id)
        
        selected_singer = None
        if song_map is not None and "singer" in song_map.columns and song_id in song_map.index:
            selected_singer = song_map.loc[song_id, "singer"]
            if isinstance(selected_singer, pd.Series):
                selected_singer = selected_singer.iloc[0]

        if selected_song_name is not None:
            if selected_singer and selected_singer != "Unknown":
                st.caption(f"Selected song: **{selected_song_name}** by **{selected_singer}** (song_id: {song_id})")
            else:
                st.caption(f"Selected song: {selected_song_name} (song_id: {song_id})")
        else:
            st.caption(f"Selected song_id: {song_id}")

        if st.button("Get recommendations", use_container_width=True):
            try:
                recommendations = recommender.recommend(song_id, topn=topn)
                if song_map is not None and not recommendations.empty:
                    recommendations = recommendations.merge(
                        song_map.reset_index(),
                        on="song_id",
                        how="left",
                    )
                    if "singer" in recommendations.columns and (recommendations["singer"] != "Unknown").any():
                        recommendations = recommendations[["song_id", "song_name", "singer", "score"]]
                    else:
                        recommendations = recommendations[["song_name", "score", "song_id"]]
                st.dataframe(recommendations, use_container_width=True, hide_index=True)
            except KeyError as error:
                st.error(str(error))

