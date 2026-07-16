from __future__ import annotations
from dataclasses import dataclass
import pandas as pd
from gensim.models import Word2Vec


@dataclass
class SongRecommender:
    model: Word2Vec

    @classmethod
    def train(
        cls,
        playlists: list[list[str]],
        vector_size: int = 32,
        window: int = 20,
        min_count: int = 1,
        workers: int = 4,
    ) -> "SongRecommender":
        model = Word2Vec(
            playlists,
            vector_size=vector_size,
            window=window,
            negative=50,
            min_count=min_count,
            workers=workers,
        )
        return cls(model=model)

    def recommend(self, song_id: str, topn: int = 5) -> pd.DataFrame:
        song_id = str(song_id)
        if song_id not in self.model.wv:
            raise KeyError(f"Song id '{song_id}' is not present in the trained model.")

        raw_recs = self.model.wv.most_similar(positive=song_id, topn=topn * 10)

        recommendations = []
        for rec_id, score in raw_recs:
            if rec_id.isdigit() and rec_id != song_id:
                recommendations.append((rec_id, score))
            if len(recommendations) >= topn:
                break
                
        return pd.DataFrame(
            {
                "song_id": [rec_id for rec_id, _ in recommendations],
                "score": [score for _, score in recommendations],
            }
        )

    def available_song_ids(self) -> list[str]:
        return sorted([token for token in self.model.wv.index_to_key if token.isdigit()])
