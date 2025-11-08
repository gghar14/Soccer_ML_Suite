# --- models/isotonic.py ---

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.model_selection import TimeSeriesSplit, KFold
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.isotonic import IsotonicRegression

# Optional advanced ML libraries
try: import xgboost as xgb; XGBOOST_AVAILABLE = True
except ImportError: XGBOOST_AVAILABLE = False
try: import lightgbm as lgb; LIGHTGBM_AVAILABLE = True
except ImportError: LIGHTGBM_AVAILABLE = False

class IsotonicDrawModel(BaseEstimator, ClassifierMixin):
    """Method 2 with OOF isotonic, soft draw bias, and prior blend."""
    def __init__(self, regressor="xgb", random_state=42, n_splits=5, draw_soft_bonus=0.0, draw_absdiff_eps=0.10, prior_blend=0.05):
        self.random_state = random_state
        self.regressor_name = regressor
        self.n_splits = n_splits
        self.draw_soft_bonus = draw_soft_bonus
        self.draw_absdiff_eps = draw_absdiff_eps
        self.prior_blend = prior_blend
        self.reg = None; self.iso_draw=None; self.clf_HA=None
        self.classes_ = np.array(["H","D","A"])
        self.draw_prior_ = None

    def _make_regressor(self):
        if self.regressor_name == "xgb" and XGBOOST_AVAILABLE:
            return xgb.XGBRegressor(n_estimators=600, max_depth=6, learning_rate=0.05, subsample=0.8, colsample_bytree=0.8, random_state=self.random_state)
        elif self.regressor_name == "lgbm" and LIGHTGBM_AVAILABLE:
            return lgb.LGBMRegressor(n_estimators=600, max_depth=6, learning_rate=0.05, subsample=0.8, colsample_bytree=0.8, random_state=self.random_state)
        else:
            return LinearRegression()

    @staticmethod
    def _ensure_goal_columns(df):
        h=next((c for c in df.columns if "home" in str(c).lower() and "goal" in str(c).lower()), None)
        a=next((c for c in df.columns if "away" in str(c).lower() and "goal" in str(c).lower()), None)
        return h,a

    @staticmethod
    def _compute_draw_prior(df):
        if all(c in df.columns for c in ['Home_Odds','Draw_Odds','Away_Odds']):
            iH,iD,iA = 1.0/df['Home_Odds'], 1.0/df['Draw_Odds'], 1.0/df['Away_Odds']
            s=(iH+iD+iA).replace(0,np.nan); trueD=(iD/s).fillna(iD)
            return float(np.clip(trueD.mean(),0.10,0.40))
        return None

    def fit(self, X_features: pd.DataFrame, df_raw: pd.DataFrame):
        h_col, a_col = self._ensure_goal_columns(df_raw)
        if not h_col or not a_col: raise ValueError("Could not locate actual goals columns.")
        
        y_goal_diff = (pd.to_numeric(df_raw[h_col], errors='coerce') - pd.to_numeric(df_raw[a_col], errors='coerce')).values
        y_res = df_raw.get("Actual", np.where(y_goal_diff>0,"H",np.where(y_goal_diff<0,"A","D"))).astype(str)

        self.draw_prior_ = self._compute_draw_prior(df_raw) or float(np.clip((y_res=="D").mean(), 0.10, 0.40))

        n=len(X_features); oof_pred=np.zeros(n,float)
        splitter = TimeSeriesSplit(n_splits=self.n_splits) if n>self.n_splits*2 else KFold(n_splits=min(5,max(2,n//5)), shuffle=True, random_state=self.random_state)
        
        for tr,va in splitter.split(X_features):
            reg = self._make_regressor().fit(X_features.iloc[tr], y_goal_diff[tr])
            oof_pred[va] = reg.predict(X_features.iloc[va])

        self.reg = self._make_regressor().fit(X_features, y_goal_diff)
        self.iso_draw = IsotonicRegression(y_min=1e-6, y_max=1-1e-6, increasing=False, out_of_bounds="clip")
        self.iso_draw.fit(np.abs(oof_pred).ravel(), (y_res=="D").astype(int))

        nd=(y_res!="D")
        if np.any(nd) and np.unique((y_res[nd]=="H")).size > 1:
            self.clf_HA=LogisticRegression(max_iter=1000, class_weight="balanced", random_state=self.random_state)
            self.clf_HA.fit(self.reg.predict(X_features).reshape(-1,1)[nd], (y_res[nd]=="H").astype(int))
        else:
            self.clf_HA=None
        return self

    def _compose_probs(self, pred_diff_vec: np.ndarray):
        pred_diff_vec = np.asarray(pred_diff_vec).reshape(-1,1)
        abs_pred = np.abs(pred_diff_vec).ravel()
        pD = self.iso_draw.predict(abs_pred)
        if self.prior_blend and self.draw_prior_ is not None:
            pD = (1.0 - self.prior_blend) * pD + self.prior_blend * self.draw_prior_
        
        remain=1.0 - pD
        pH_cond = self.clf_HA.predict_proba(pred_diff_vec)[:,1] if self.clf_HA else (1.0 + np.sign(pred_diff_vec).ravel()) / 2.0
        
        pH, pA = remain * pH_cond, remain * (1.0 - pH_cond)
        probs = np.vstack([pH, pD, pA]).T
        probs = np.clip(probs, 1e-8, 1.0)
        return probs / np.maximum(probs.sum(axis=1, keepdims=True), 1e-8), abs_pred

    def predict_proba(self, X_features: pd.DataFrame):
        pred_diff=self.reg.predict(X_features)
        probs,_=self._compose_probs(pred_diff)
        return probs

    def predict(self, X_features: pd.DataFrame):
        probs, _ = self._compose_probs(self.reg.predict(X_features))
        return self.classes_[probs.argmax(axis=1)]