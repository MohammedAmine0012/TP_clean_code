from typing import Any, Optional
from sklearn.ensemble import RandomForestClassifier as SkRandomForestClassifier
from .abstract_model import MLModel
from config.settings import DEFAULT_CONFIG


class RandomForestClassifier(MLModel):
    """
    Random Forest classifier for binary classification.
    Wrapper around sklearn's RandomForestClassifier.
    """
    
    def __init__(
        self,
        n_estimators: int = None,
        max_depth: Optional[int] = None,
        random_state: int = None,
        **kwargs: Any
    ):
        """
        Initialize the Random Forest classifier.
        
        Args:
            n_estimators: Number of trees in the forest
            max_depth: Maximum depth of the trees (None means no limit)
            random_state: Random state for reproducibility
            **kwargs: Additional arguments to pass to sklearn RandomForestClassifier
        """
        config = DEFAULT_CONFIG['random_forest']
        self.n_estimators = n_estimators if n_estimators is not None else config['n_estimators']
        self.max_depth = max_depth if max_depth is not None else config.get('max_depth')
        self.random_state = random_state if random_state is not None else config['random_state']
        self.kwargs = kwargs
        super().__init__()
    
    def _build_estimator(self) -> None:
        """Build the RandomForestClassifier estimator."""
        self.estimator = SkRandomForestClassifier(
            n_estimators=self.n_estimators,
            max_depth=self.max_depth,
            random_state=self.random_state,
            **self.kwargs
        )
    
    def get_feature_importance(self) -> Any:
        """
        Get the feature importances from the Random Forest.
        
        Returns:
            importances: Array of feature importances
        """
        self._check_trained()
        return self.estimator.feature_importances_
    
    def get_tree_count(self) -> int:
        """
        Get the number of estimators (trees).
        
        Returns:
            n_estimators: Number of trees in the forest
        """
        return self.n_estimators

