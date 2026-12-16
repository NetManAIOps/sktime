"""The subset multivariate collective and point anomalies (MVCAPA) algorithm."""

import numpy as np
import pandas as pd

from sktime.detection.base import BaseDetector


class MVCAPA(BaseDetector):
    """MVCAPA = Multivariate collective and point anomaly detection, from skchange.

    Delegates to ``skchange.anomaly_detectors.MVCAPA`` when available, or to
    ``skchange.anomaly_detectors.CAPA(find_affected_components=True, ...)`` on
    ``skchange>=0.10`` where MVCAPA was unified into CAPA.

    An efficient implementation of the MVCAPA algorithm [1]_ for anomaly detection.

    Parameters
    ----------
    collective_saving : BaseSaving or BaseCost, optional (default=L2Cost(0.0))
        The saving function to use for collective anomaly detection.
    point_saving : BaseSaving or BaseCost, optional (default=L2Cost(0.0))
        The saving function to use for point anomaly detection.
    collective_penalty : str or float or Callable, optional, default="combined"
        Penalty function or value for collective anomalies.
    collective_penalty_scale : float, optional, default=2.0
        Scaling factor for the collective penalty.
    point_penalty : str or float or Callable, optional, default="sparse"
        Penalty function or value for point anomalies.
    point_penalty_scale : float, optional, default=2.0
        Scaling factor for the point penalty.
    min_segment_length : int, optional, default=2
        Minimum length of a segment.
    max_segment_length : int, optional, default=1000
        Maximum length of a segment.
    ignore_point_anomalies : bool, optional, default=False
        If True, detected point anomalies are not returned by `predict`.

    References
    ----------
    .. [1] Fisch, A. T., Eckley, I. A., & Fearnhead, P. (2022). Subset multivariate
       collective and point anomaly detection. Journal of Computational and Graphical
       Statistics, 31(2), 574-585.
    """

    _tags = {
        # packaging info
        # --------------
        "authors": ["Tveten"],
        "maintainers": ["Tveten"],
        "python_dependencies": "skchange>=0.6.0",
        # estimator type
        # --------------
        "task": "anomaly_detection",
        "learning_type": "unsupervised",
        "capability:missing_values": False,
        "capability:multivariate": True,
        "fit_is_empty": False,
    }

    def __init__(
        self,
        collective_saving=None,
        point_saving=None,
        collective_penalty="combined",
        collective_penalty_scale: float = 2.0,
        point_penalty="sparse",
        point_penalty_scale: float = 2.0,
        min_segment_length: int = 2,
        max_segment_length: int = 1000,
        ignore_point_anomalies: bool = False,
    ):
        self.collective_saving = collective_saving
        self.point_saving = point_saving
        self.collective_penalty = collective_penalty
        self.collective_penalty_scale = collective_penalty_scale
        self.point_penalty = point_penalty
        self.point_penalty_scale = point_penalty_scale
        self.min_segment_length = min_segment_length
        self.max_segment_length = max_segment_length
        self.ignore_point_anomalies = ignore_point_anomalies
        super().__init__()

    def _build_skchange_detector(self):
        import skchange.anomaly_detectors as ad

        if hasattr(ad, "MVCAPA"):
            return ad.MVCAPA(
                collective_saving=self.collective_saving,
                point_saving=self.point_saving,
                collective_penalty=self.collective_penalty,
                collective_penalty_scale=self.collective_penalty_scale,
                point_penalty=self.point_penalty,
                point_penalty_scale=self.point_penalty_scale,
                min_segment_length=self.min_segment_length,
                max_segment_length=self.max_segment_length,
                ignore_point_anomalies=self.ignore_point_anomalies,
            )

        seg_pen = (
            self.collective_penalty
            if isinstance(self.collective_penalty, (int, float, np.ndarray))
            else None
        )
        pt_pen = (
            self.point_penalty
            if isinstance(self.point_penalty, (int, float, np.ndarray))
            else None
        )
        return ad.CAPA(
            segment_saving=self.collective_saving,
            segment_penalty=seg_pen,
            point_saving=self.point_saving,
            point_penalty=pt_pen,
            min_segment_length=self.min_segment_length,
            max_segment_length=self.max_segment_length,
            ignore_point_anomalies=self.ignore_point_anomalies,
            find_affected_components=True,
        )

    def _fit(self, X, y=None):
        self._detector = self._build_skchange_detector()
        self._detector.fit(X, y)
        return self

    def _predict(self, X):
        res = self._detector.predict(X)
        if isinstance(res, pd.DataFrame) and "ilocs" in res.columns:
            return res[["ilocs"]]
        return res

    @classmethod
    def get_test_params(cls, parameter_set="default"):
        return [
            {"min_segment_length": 2, "max_segment_length": 50},
            {
                "min_segment_length": 3,
                "max_segment_length": 50,
                "ignore_point_anomalies": True,
            },
        ]
