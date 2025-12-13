from typing import Any, Optional
from sklearn.svm import SVC
from .abstract_model import MLModel
from config.settings import DEFAULT_CONFIG


class SVMClassifier(MLModel):
    """
    Support Vector Machine classifier for binary classification.
    Wrapper around sklearn's SVC with probability enabled.
    """

    def __init__(
        self,
        C: float = None,
        kernel: str = None,
        gamma: Optional[str] = None,
        random_state: Optional[int] = None,
        probability: bool = True,
        **kwargs: Any,
    ):
        config = DEFAULT_CONFIG.get('svm', {
            'C': 1.0,
            'kernel': 'rbf',
            'gamma': 'scale',
            'random_state': DEFAULT_CONFIG['logistic_regression']['random_state'],
            'probability': True,
        })
        self.C = C if C is not None else config['C']
        self.kernel = kernel if kernel is not None else config['kernel']
        self.gamma = gamma if gamma is not None else config['gamma']
        self.random_state = random_state if random_state is not None else config['random_state']
        self.probability = probability if probability is not None else config.get('probability', True)
        self.kwargs = kwargs
        super().__init__()

    def _build_estimator(self) -> None:
        self.estimator = SVC(
            C=self.C,
            kernel=self.kernel,
            gamma=self.gamma,
            probability=self.probability,
            random_state=self.random_state,
            **self.kwargs,
        )
