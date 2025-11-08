# --- models/malp.py ---

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.linear_model import Ridge, LogisticRegression
from sklearn.isotonic import IsotonicRegression
from sklearn.model_selection import TimeSeriesSplit, KFold

class ImprovedMalpClassifier(BaseEstimator, ClassifierMixin):
    """Enhanced MALP with betting-focused improvements"""
    
    def __init__(self, regressor='ridge', n_splits=5, random_state=42, 
                 prior_blend=0.02, alpha=1.0, draw_boost=1.05):
        self.regressor = regressor
        self.n_splits = n_splits
        self.random_state = random_state
        self.prior_blend = prior_blend
        self.alpha = alpha
        self.draw_boost = draw_boost
        self.reg_ = None
        self.iso_draw_ = None
        self.ha_clf_ = None
        self.classes_ = None
        self.draw_prior_ = None
        self.feature_importances_ = None

    def _make_reg(self):
        return Ridge(alpha=self.alpha, random_state=self.random_state)

    def fit(self, X, y):
        y_series = pd.Series(y)
        self._numeric_fit_ = np.issubdtype(y_series.dtype, np.number)
        y = y_series.map({0: 'A', 1: 'D', 2: 'H'}) if self._numeric_fit_ else y_series.astype(str).str.upper()

        self.classes_ = np.array(['H', 'D', 'A'])
        y_gd = y.map({'H': 1.0, 'D': 0.0, 'A': -1.0}).values

        if hasattr(X, 'join') and isinstance(X, pd.DataFrame) and set(['Home_Odds','Draw_Odds','Away_Odds']).issubset(X.columns):
            iH, iD, iA = 1.0 / X['Home_Odds'], 1.0 / X['Draw_Odds'], 1.0 / X['Away_Odds']
            s = (iH + iD + iA).replace(0, np.nan)
            trueD = (iD / s).clip(0.10, 0.45)
            self.draw_prior_ = float(trueD.fillna(trueD.mean()).mean())
        else:
            self.draw_prior_ = float(np.clip((y == 'D').mean(), 0.15, 0.35))

        X = pd.DataFrame(X).copy().select_dtypes(exclude=['datetime64[ns]'])
        
        n = len(X)
        oof = np.zeros(n, float)
        splitter = TimeSeriesSplit(n_splits=self.n_splits) if n > self.n_splits * 10 else KFold(n_splits=min(5, max(2, n // 5)), shuffle=True, random_state=self.random_state)
        
        for tr, va in splitter.split(X):
            reg = self._make_reg().fit(X.iloc[tr], y_gd[tr])
            oof[va] = reg.predict(X.iloc[va])

        self.reg_ = self._make_reg().fit(X, y_gd)
        if hasattr(self.reg_, 'coef_'): self.feature_importances_ = np.abs(self.reg_.coef_)

        abs_oof_clipped = np.clip(np.abs(oof).ravel(), 0, 3.0)
        is_draw = (y.values == 'D').astype(int)
        self.iso_draw_ = IsotonicRegression(y_min=0.05, y_max=0.55, increasing=False, out_of_bounds='clip').fit(abs_oof_clipped, is_draw)

        mask_nd = (y.values != 'D')
        if mask_nd.sum() >= 2 and len(np.unique(y.values[mask_nd] == 'H')) > 1:
            self.ha_clf_ = LogisticRegression(max_iter=1000, class_weight='balanced', C=1.0, random_state=self.random_state)
            pred_full = self.reg_.predict(X).reshape(-1, 1)
            pred_features = np.hstack([pred_full, pred_full ** 2])
            self.ha_clf_.fit(pred_features[mask_nd], (y.values[mask_nd] == 'H').astype(int))
        else:
            self.ha_clf_ = None
        return self

    def predict_proba(self, X):
        X = pd.DataFrame(X).copy()
        pred = np.clip(self.reg_.predict(X), -3.0, 3.0)
        abs_pred = np.abs(pred).ravel()
        pD = self.iso_draw_.predict(np.clip(abs_pred, 0, 3.0))
        
        if self.prior_blend and self.draw_prior_ is not None:
            pD = (1.0 - self.prior_blend) * pD + self.prior_blend * self.draw_prior_
            pD = np.clip(pD * self.draw_boost, 0.05, 0.55)

        remain = 1.0 - pD
        if self.ha_clf_ is not None:
            pred_features = np.hstack([pred.reshape(-1, 1), pred.reshape(-1, 1) ** 2])
            pH_cond = self.ha_clf_.predict_proba(pred_features)[:, 1]
        else:
            pH_cond = 1 / (1 + np.exp(-pred.ravel() * 0.8))

        pH, pA = remain * pH_cond, remain * (1.0 - pH_cond)
        probs = np.vstack([pH, pD, pA]).T
        probs = np.clip(probs, 0.01, 0.95)
        return probs / np.maximum(probs.sum(axis=1, keepdims=True), 0.01)

    def predict(self, X):
        probs = self.predict_proba(X)
        idx = probs.argmax(axis=1)
        labels = np.array([self.classes_[i] for i in idx])
        
        if getattr(self, '_numeric_fit_', False):
            inv = {'A': 0, 'D': 1, 'H': 2}
            return np.array([inv.get(l, 1) for l in labels])
        return labels