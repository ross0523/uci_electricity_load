# utils/model_wrappers.py

from lightgbm import LGBMRegressor
from mapie.quantile_regression import MapieQuantileRegressor

def train_quantile_model(X_train, y_train, alpha=0.9, params=None):
    """
    Train a LightGBM quantile regression model for a specific quantile.
    
    Parameters:
        X_train (np.ndarray or pd.DataFrame): Feature matrix
        y_train (np.ndarray or pd.Series): Target vector
        alpha (float): Quantile to predict (e.g. 0.5 for P50, 0.9 for P90)
        params (dict): Optional LightGBM hyperparameters

    Returns:
        model (LGBMRegressor): Trained quantile regression model
    """
    if params is None:
        params = {
            'n_estimators': 100,
            'learning_rate': 0.05,
            'min_child_samples': 20,
            'subsample': 0.8,
            'colsample_bytree': 0.8,
            'random_state': 42
        }

    model = LGBMRegressor(objective='quantile', alpha=alpha, **params)
    model.fit(X_train, y_train)
    return model


def calibrate_quantile_model(model, X_calib, y_calib, alpha=0.1, method="naive"):
    """
    Wrap a trained quantile model with MAPIE for conformal calibration.

    Parameters:
        model (LGBMRegressor): Pre-trained quantile regression model
        X_calib (np.ndarray): Calibration features
        y_calib (np.ndarray): Calibration targets
        alpha (float): Miscoverage rate (e.g. 0.1 for 90% coverage)
        method (str): MAPIE method (e.g. "naive", "base", "cumulated_distribution")

    Returns:
        mapie_model (MapieQuantileRegressor): Calibrated prediction model
    """
    mapie = MapieQuantileRegressor(estimator=model, alpha=alpha, method=method)
    mapie.fit(X_calib, y_calib)
    return mapie