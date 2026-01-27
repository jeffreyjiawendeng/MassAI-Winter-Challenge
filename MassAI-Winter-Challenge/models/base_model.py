from abc import ABC, abstractmethod
from sklearn.metrics import roc_auc_score

class BaseModel(ABC):
    """
    Base class for all models.
    """
    def __init__(self, model_name="BaseModel"):
        self.model_name = model_name
        self.classifier = None

    @abstractmethod
    def transform(self, X):
        """
        Logic to convert raw text X into features.
        
        :param X: Array-like of shape (n_samples, n_features)
            Input features.
        :return: Array-like of shape (n_samples, n_features)
            Converted features.
        """
        pass

    def fit(self, X, y):
        """
        Fit model.
        
        :param X: Array-like of shape (n_samples, n_features)
            Training features.
        :param y: Array-like of shape (n_samples,)
            Training labels.
        :return: None
        """     
        if self.classifier is None:
            raise ValueError("Classifier is not instantiated.")

        X_transformed = self.transform(X)
        self.classifier.fit(X_transformed, y)
        return self

    def predict(self, X):
        """
        Predict using model.
        
        :param X: Array-like of shape (n_samples, n_features)
            Sample features.
        :return: Array-like of shape (n_samples,)
            Predicted labels.
        """
        if self.classifier is None:
            raise ValueError("Classifier is not instantiated.")

        X_transformed = self.transform(X)
        return self.classifier.predict(X_transformed)

    def predict_proba(self, X):
        """
        Predict class probabilities using model.
        
        :param X: Array-like of shape (n_samples, n_features)
            Sample features.
        :return: Array-like of shape (n_samples, n_classes)
            Predicted class probabilities.
        """
        if self.classifier is None:
            raise ValueError("Classifier is not instantiated.")

        X_transformed = self.transform(X)
        return self.classifier.predict_proba(X_transformed)

    def score(self, X, y):
        """
        Return the mean accuracy on the given test data and labels.

        :param X: Array-like of shape (n_samples, n_features)
            Test samples.
        :param y: Array-like of shape (n_samples,)
            True labels for X.
        :return: float
            Mean accuracy.
        """
        if self.classifier is None:
            raise ValueError("Classifier is not instantiated.")

        X_transformed = self.transform(X)
        return self.classifier.score(X_transformed, y)

    def evaluate(self, X, y):
        """
        Evaluate model using ROC AUC score.

        :param X: Array-like of shape (n_samples, n_features)
            Test features.
        :param y: Array-like of shape (n_samples,)
            True labels.
        :return: float
            ROC AUC score.
        """
        # Use predict_proba to get probabilities for the positive class
        predicted_probabilities = self.predict_proba(X)[:, 1]
        return roc_auc_score(y, predicted_probabilities)


