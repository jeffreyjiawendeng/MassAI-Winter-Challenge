import re
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.pipeline import Pipeline, FeatureUnion
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.naive_bayes import ComplementNB, MultinomialNB
from sklearn.calibration import CalibratedClassifierCV
from .base_model import BaseModel

class ColumnSelector(BaseEstimator, TransformerMixin):
    """
    Transformer to select a specific column from the DataFrame.
    """
    def __init__(self, key):
        self.key = key

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        return X[self.key].fillna("").astype(str)

class DigitNormalizer(BaseEstimator, TransformerMixin):
    """
    Transformer to normalize digits in text (replace with 0).
    """
    def fit(self, X, y=None):
        return self

    def transform(self, X):
        return [re.sub(r"\d", "0", str(text)) for text in X]

class FeatureBuilder(FeatureUnion):
    """
    Builder class to construct the Feature Union for TF-IDF.
    """
    def __init__(self, char_ngram_range=(3, 5), word_ngram_range=(1, 2), min_df=2, use_char_ngrams=True, use_word_ngrams=False):
        self.char_ngram_range = char_ngram_range
        self.word_ngram_range = word_ngram_range
        self.min_df = min_df
        self.use_char_ngrams = use_char_ngrams
        self.use_word_ngrams = use_word_ngrams
        
        transformer_list = []

        # Character N-Grams
        if use_char_ngrams:
            raw_char = TfidfVectorizer(
                analyzer="char",
                ngram_range=char_ngram_range,
                min_df=min_df,
                sublinear_tf=True
            )
            
            norm_char = Pipeline([
                ("normalizer", DigitNormalizer()),
                ("tfidf", TfidfVectorizer(
                    analyzer="char",
                    ngram_range=char_ngram_range,
                    min_df=min_df,
                    sublinear_tf=True
                ))
            ])
            
            transformer_list.append(("raw_char", raw_char))
            transformer_list.append(("norm_char", norm_char))

        # Word N-Grams
        if use_word_ngrams:
            raw_word = TfidfVectorizer(
                ngram_range=word_ngram_range,
                min_df=min_df,
                sublinear_tf=True
            )

            norm_word = Pipeline([
                ("normalizer", DigitNormalizer()),
                ("tfidf", TfidfVectorizer(
                    ngram_range=word_ngram_range,
                    min_df=min_df,
                    sublinear_tf=True
                ))
            ])

            transformer_list.append(("raw_word", raw_word))
            transformer_list.append(("norm_word", norm_word))

        if not transformer_list:
            raise ValueError("Must select at least one feature type.")

        super().__init__(transformer_list)

class TFIDFLogisticModel(BaseModel):
    def __init__(self, char_ngram_range=(3, 5), word_ngram_range=(1, 2), min_df=2, C=1.0, use_char_ngrams=True, use_word_ngrams=False):
        super().__init__(model_name="TF-IDF with Logistic Regression")
        
        # Column Selector
        selector = ColumnSelector(key="msg_content")

        # Feature Builder
        features = FeatureBuilder(
            char_ngram_range=char_ngram_range,
            word_ngram_range=word_ngram_range,
            min_df=min_df,
            use_char_ngrams=use_char_ngrams,
            use_word_ngrams=use_word_ngrams
        )
        
        # Logistic Regression Classifier
        classifier = LogisticRegression(solver="saga", class_weight="balanced", C=C, max_iter=1000, n_jobs=-1)

        # Classification Pipeline
        self.classifier = Pipeline([
            ("selector", selector),
            ("features", features),
            ("classifier", classifier)
        ])

    def transform(self, X):
        return X

class TFIDFSVMModel(BaseModel):
    def __init__(self, char_ngram_range=(3, 5), word_ngram_range=(1, 2), min_df=2, C=1.0, use_char_ngrams=True, use_word_ngrams=False):
        super().__init__(model_name="TF-IDF with Linear SVM (Calibrated)")
        
        # Column Selector
        selector = ColumnSelector(key="msg_content")

        # Feature Builder
        features = FeatureBuilder(
            char_ngram_range=char_ngram_range,
            word_ngram_range=word_ngram_range,
            min_df=min_df,
            use_char_ngrams=use_char_ngrams,
            use_word_ngrams=use_word_ngrams
        )

        # Linear Support Vector Machine
        base_classifier = LinearSVC(dual=False, class_weight="balanced", C=C, random_state=42)
        
        # Probability Calibrated Classifier
        classifier = CalibratedClassifierCV(estimator=base_classifier, method="sigmoid", cv=5)

        # Classification Pipeline
        self.classifier = Pipeline([
            ("selector", selector),
            ("features", features),
            ("classifier", classifier)
        ])

    def transform(self, X):
        return X

class TFIDFComplementNBModel(BaseModel):
    def __init__(self, char_ngram_range=(3, 5), word_ngram_range=(1, 2), min_df=2, alpha=1.0, use_char_ngrams=True, use_word_ngrams=True):
        super().__init__(model_name="Complement Naive Bayes")
        
        # Column Selector
        selector = ColumnSelector(key="msg_content")
        
        # Feature Builder
        features = FeatureBuilder(
            char_ngram_range=char_ngram_range,
            word_ngram_range=word_ngram_range,
            min_df=min_df,
            use_char_ngrams=use_char_ngrams,
            use_word_ngrams=use_word_ngrams
        )

        # Complement Naive Bayes Classifier
        classifier = ComplementNB(alpha=alpha)

        # Classification Pipeline
        self.classifier = Pipeline([
            ("selector", selector),
            ("features", features),
            ("classifier", classifier)
        ])

    def transform(self, X):
        return X

class TFIDFMultinomialNBModel(BaseModel):
    def __init__(self, char_ngram_range=(3, 5), word_ngram_range=(1, 2), min_df=2, alpha=1.0, use_char_ngrams=True, use_word_ngrams=True):
        super().__init__(model_name="Multinomial Naive Bayes")
        
        # Column Selector
        selector = ColumnSelector(key="msg_content")
        
        # Feature Builder
        features = FeatureBuilder(
            char_ngram_range=char_ngram_range,
            word_ngram_range=word_ngram_range,
            min_df=min_df,
            use_char_ngrams=use_char_ngrams,
            use_word_ngrams=use_word_ngrams
        )

        # Multinomial Naive Bayes Classifier
        classifier = MultinomialNB(alpha=alpha)

        # Classification Pipeline
        self.classifier = Pipeline([
            ("selector", selector),
            ("features", features),
            ("classifier", classifier)
        ])

    def transform(self, X):
        return X
        