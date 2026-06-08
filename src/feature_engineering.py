from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.compose import ColumnTransformer

def build_preprocessor():
    return ColumnTransformer(
        transformers=[
            ('text', TfidfVectorizer(
                max_features=3000,
                ngram_range=(1, 2),
                min_df=3
            ), 'chords')
        ]
    )