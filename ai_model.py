"""
AI 趨勢波段預測模型 (AI Trend Swing Classifier - Calibrated & Vectorized)
基於向量化漸進提升樹 (GBDT) 與樣本外機率校準 (Out-of-Sample Calibration)，
具備防未來函數的時間序列劃分、驗證精度阻尼保護與向量化高速推論。
"""

import json
import numpy as np
from pathlib import Path
from typing import Dict, Any, Optional, List
from features import FEATURE_NAMES


class PureNumpyEnsembleClassifier:
    """向量化漸進提升分類器 (Pure-NumPy Gradient Boosted Decision Ensemble)"""

    def __init__(
        self,
        n_estimators: int = 50,
        learning_rate: float = 0.08,
        max_depth: int = 2,
        l2_reg: float = 1.5,
        random_state: int = 42,
    ):
        self.n_estimators = n_estimators
        self.learning_rate = learning_rate
        self.max_depth = max_depth
        self.l2_reg = l2_reg
        self.random_state = random_state
        self.trees: List[Dict[str, Any]] = []
        self.bias: float = 0.0
        self.feature_importances_: np.ndarray = np.zeros(len(FEATURE_NAMES))

    def _sigmoid(self, z: np.ndarray) -> np.ndarray:
        return 1.0 / (1.0 + np.exp(-np.clip(z, -20.0, 20.0)))

    def _build_tree_node(
        self,
        X: np.ndarray,
        residuals: np.ndarray,
        hessians: np.ndarray,
        depth: int,
        rng: np.random.Generator,
    ) -> Dict[str, Any]:
        n_samples, n_features = X.shape
        sum_grad = float(np.sum(residuals))
        sum_hess = float(np.sum(hessians))
        leaf_value = float(sum_grad / (sum_hess + self.l2_reg))

        if depth >= self.max_depth or n_samples < 14:
            return {"is_leaf": True, "value": leaf_value}

        best_feat = -1
        best_thresh = 0.0
        best_gain = -1.0
        best_left_idx = None
        best_right_idx = None

        cand_feats = rng.choice(n_features, size=min(n_features, 12), replace=False)
        current_loss_score = (sum_grad ** 2) / (sum_hess + self.l2_reg)

        for feat in cand_feats:
            col = X[:, feat]
            thresholds = np.percentile(col, [15, 25, 40, 50, 60, 75, 85])
            for th in thresholds:
                left_mask = col <= th
                n_l = int(np.sum(left_mask))
                n_r = n_samples - n_l
                if n_l < 7 or n_r < 7:
                    continue

                right_mask = ~left_mask
                g_l = float(np.sum(residuals[left_mask]))
                h_l = float(np.sum(hessians[left_mask]))
                g_r = sum_grad - g_l
                h_r = sum_hess - h_l

                gain = 0.5 * (
                    (g_l ** 2) / (h_l + self.l2_reg)
                    + (g_r ** 2) / (h_r + self.l2_reg)
                    - current_loss_score
                )
                if gain > best_gain:
                    best_gain = gain
                    best_feat = int(feat)
                    best_thresh = float(th)
                    best_left_idx = left_mask
                    best_right_idx = right_mask

        if best_gain > 0.06 and best_left_idx is not None and best_right_idx is not None:
            self.feature_importances_[best_feat] += best_gain
            left_child = self._build_tree_node(
                X[best_left_idx], residuals[best_left_idx], hessians[best_left_idx], depth + 1, rng
            )
            right_child = self._build_tree_node(
                X[best_right_idx], residuals[best_right_idx], hessians[best_right_idx], depth + 1, rng
            )
            return {
                "is_leaf": False,
                "feat": best_feat,
                "thresh": best_thresh,
                "left": left_child,
                "right": right_child,
            }

        return {"is_leaf": True, "value": leaf_value}

    def _predict_tree_batch(self, node: Dict[str, Any], X: np.ndarray) -> np.ndarray:
        """向量化批次推論單棵決策樹，大幅降低低配主機 CPU 消耗"""
        if node["is_leaf"]:
            return np.full(X.shape[0], node["value"], dtype=float)
        out = np.empty(X.shape[0], dtype=float)
        left_mask = X[:, node["feat"]] <= node["thresh"]
        if np.any(left_mask):
            out[left_mask] = self._predict_tree_batch(node["left"], X[left_mask])
        if np.any(~left_mask):
            out[~left_mask] = self._predict_tree_batch(node["right"], X[~left_mask])
        return out

    def fit(self, X: np.ndarray, y: np.ndarray):
        n_samples, n_features = X.shape
        self.feature_importances_ = np.zeros(n_features, dtype=float)
        self.trees = []
        rng = np.random.default_rng(self.random_state)

        pos_count = max(int(np.sum(y == 1)), 1)
        neg_count = max(int(np.sum(y == 0)), 1)
        pos_weight = float(np.sqrt(neg_count / pos_count))
        weights = np.where(y == 1, pos_weight, 1.0)

        p_init = float(np.clip(np.sum(y * weights) / np.sum(weights), 0.05, 0.95))
        self.bias = float(np.log(p_init / (1.0 - p_init)))
        f = np.full(n_samples, self.bias, dtype=float)

        for _ in range(self.n_estimators):
            p = self._sigmoid(f)
            residuals = weights * (y - p)
            hessians = weights * (p * (1.0 - p))

            tree = self._build_tree_node(X, residuals, hessians, depth=0, rng=rng)
            self.trees.append(tree)
            f += self.learning_rate * self._predict_tree_batch(tree, X)

        tot = float(np.sum(self.feature_importances_))
        if tot > 0:
            self.feature_importances_ /= tot

    def predict_logits(self, X: np.ndarray) -> np.ndarray:
        f = np.full(X.shape[0], self.bias, dtype=float)
        for tree in self.trees:
            f += self.learning_rate * self._predict_tree_batch(tree, X)
        return f

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        p1 = self._sigmoid(self.predict_logits(X))
        return np.column_stack([1.0 - p1, p1])


class AISwingModel:
    """高階 AI 趨勢波段模型封裝器 (含穩健標準化與樣本外機率校準)"""

    def __init__(self):
        self.scaler_mean: Optional[np.ndarray] = None
        self.scaler_std: Optional[np.ndarray] = None
        self.model: Optional[PureNumpyEnsembleClassifier] = None
        self.feature_names = FEATURE_NAMES
        self.trained_metrics: Dict[str, Any] = {}

        self.calib_mean: float = 0.0
        self.calib_std: float = 1.0
        self.calib_scale: float = 1.0

    def _normalize(self, X: np.ndarray, fit: bool = False) -> np.ndarray:
        if fit:
            self.scaler_mean = np.nanmean(X, axis=0)
            self.scaler_std = np.nanstd(X, axis=0)
            self.scaler_std[self.scaler_std == 0] = 1.0

        X_clean = np.where(np.isnan(X), self.scaler_mean if self.scaler_mean is not None else 0.0, X)
        z = (X_clean - self.scaler_mean) / self.scaler_std
        return np.clip(z, -6.0, 6.0)

    def _sigmoid(self, z: np.ndarray) -> np.ndarray:
        return 1.0 / (1.0 + np.exp(-np.clip(z, -15.0, 15.0)))

    def train(self, X: np.ndarray, y: np.ndarray, train_ratio: float = 0.8) -> Dict[str, Any]:
        """時序防未來函數劃分訓練模型 (80% 歷史訓練，20% 樣本外驗證與機率校準)"""
        n_samples = len(y)
        split_idx = int(n_samples * train_ratio)

        X_train_raw, y_train = X[:split_idx], y[:split_idx]
        X_val_raw, y_val = X[split_idx:], y[split_idx:]

        X_train = self._normalize(X_train_raw, fit=True)
        X_val = self._normalize(X_val_raw, fit=False)

        self.model = PureNumpyEnsembleClassifier(n_estimators=45, learning_rate=0.08, max_depth=2, l2_reg=1.5)
        self.model.fit(X_train, y_train)

        val_logits = self.model.predict_logits(X_val)
        if len(val_logits) >= 20:
            self.calib_mean = float(np.mean(val_logits))
            self.calib_std = float(max(np.std(val_logits), 1e-4))
        else:
            train_logits = self.model.predict_logits(X_train)
            self.calib_mean = float(np.mean(train_logits))
            self.calib_std = float(max(np.std(train_logits), 1e-4))

        raw_val_z = (val_logits - self.calib_mean) / self.calib_std
        raw_val_probs = self._sigmoid(raw_val_z)

        threshold = 0.62
        val_preds = (raw_val_probs >= threshold).astype(int)

        accuracy = float(np.mean(val_preds == y_val))
        tp = int(np.sum((val_preds == 1) & (y_val == 1)))
        fp = int(np.sum((val_preds == 1) & (y_val == 0)))
        fn = int(np.sum((val_preds == 0) & (y_val == 1)))
        tn = int(np.sum((val_preds == 0) & (y_val == 0)))

        precision = float(tp / (tp + fp)) if (tp + fp) > 0 else 0.0
        recall = float(tp / (tp + fn)) if (tp + fn) > 0 else 0.0
        f1 = float(2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0

        if (tp + fp) >= 5 and precision < 0.45:
            self.calib_scale = float(np.clip(0.65 + precision * 0.6, 0.70, 0.95))
        else:
            self.calib_scale = 1.0

        self.trained_metrics = {
            "total_samples": n_samples,
            "train_samples": split_idx,
            "val_samples": n_samples - split_idx,
            "positive_wave_ratio": float(np.mean(y_train)),
            "val_accuracy": round(accuracy * 100, 2),
            "val_precision": round(precision * 100, 2),
            "val_recall": round(recall * 100, 2),
            "val_f1": round(f1, 4),
            "calib_scale": round(self.calib_scale, 3),
            "confusion_matrix": {"tp": tp, "fp": fp, "fn": fn, "tn": tn},
        }
        return self.trained_metrics

    def predict_bullish_prob(self, X: np.ndarray) -> np.ndarray:
        """預測 K 線出現多頭趨勢波段的校準信心指數 (0.0 ~ 1.0)"""
        if self.model is None or self.scaler_mean is None:
            raise RuntimeError("模型尚未訓練或載入！請先執行 train 指令。")
        X_norm = self._normalize(X, fit=False)
        logits = self.model.predict_logits(X_norm)
        calib_z = ((logits - self.calib_mean) / self.calib_std) * self.calib_scale
        return self._sigmoid(calib_z)

    def get_feature_importances(self) -> Dict[str, float]:
        if self.model is None:
            return {}
        imp = self.model.feature_importances_
        sorted_indices = np.argsort(imp)[::-1]
        return {self.feature_names[i]: round(float(imp[i] * 100), 2) for i in sorted_indices}

    def save(self, file_path: Path):
        data = {
            "scaler_mean": self.scaler_mean.tolist() if self.scaler_mean is not None else [],
            "scaler_std": self.scaler_std.tolist() if self.scaler_std is not None else [],
            "calib_mean": self.calib_mean,
            "calib_std": self.calib_std,
            "calib_scale": self.calib_scale,
            "bias": self.model.bias if self.model else 0.0,
            "trees": self.model.trees if self.model else [],
            "feature_importances": self.model.feature_importances_.tolist() if self.model else [],
            "metrics": self.trained_metrics,
        }
        with open(file_path, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=2)

    def load(self, file_path: Path):
        with open(file_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        self.scaler_mean = np.array(data["scaler_mean"], dtype=float)
        self.scaler_std = np.array(data["scaler_std"], dtype=float)
        self.calib_mean = float(data.get("calib_mean", 0.0))
        self.calib_std = float(max(data.get("calib_std", 1.0), 1e-4))
        self.calib_scale = float(data.get("calib_scale", 1.0))
        self.model = PureNumpyEnsembleClassifier()
        self.model.bias = float(data["bias"])
        self.model.trees = data["trees"]
        self.model.feature_importances_ = np.array(data["feature_importances"], dtype=float)
        self.trained_metrics = data.get("metrics", {})
