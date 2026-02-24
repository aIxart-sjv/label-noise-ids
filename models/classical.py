from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC


def get_logistic():
    """
    Returns Logistic Regression model
    """
    model = LogisticRegression(
        max_iter=1000,
        random_state=42
    )
    return model


def get_random_forest():
    """
    Returns Random Forest model
    """
    model = RandomForestClassifier(
        n_estimators=100,
        random_state=42,
        n_jobs=-1
    )
    return model


def get_svm():
    """
    Returns Support Vector Machine model
    """
    model = SVC(
        kernel="rbf",
        probability=True,
        random_state=42
    )
    return model


def get_all_classical_models():
    """
    Returns dictionary of all classical models
    """
    return {
        "Logistic Regression": get_logistic(),
        "Random Forest": get_random_forest(),
        "SVM": get_svm()
    }