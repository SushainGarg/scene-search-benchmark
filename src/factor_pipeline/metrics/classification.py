"""
Classification metrics for evaluating semantic classification quality.

Metrics for measuring how well models classify images into semantic
categories (weather, environment, lighting, etc.).
"""

from typing import List, Dict, Any, Optional
from collections import Counter
import numpy as np

from .base import Metric


class Accuracy(Metric):
    """
    Classification Accuracy: Fraction of correctly classified samples.
    
    Accuracy = (# correct) / (total samples)
    
    Example:
        >>> metric = Accuracy()
        >>> metric.compute({"y_true": [0,1,1,0], "y_pred": [0,1,0,0]})
        {"accuracy": 0.75}
    """
    
    def compute(self, data: Dict[str, Any]) -> Dict[str, float]:
        y_true = data["y_true"]
        y_pred = data["y_pred"]
        
        if len(y_true) == 0:
            return {"accuracy": 0.0}
        
        correct = sum(1 for t, p in zip(y_true, y_pred) if t == p)
        return {"accuracy": correct / len(y_true)}


class Precision(Metric):
    """
    Classification Precision: Fraction of positive predictions that are correct.
    
    For multi-class, supports micro, macro, and weighted averaging.
    
    Args:
        average: 'micro', 'macro', 'weighted', or None for per-class
        
    Example:
        >>> metric = Precision(average='macro')
        >>> metric.compute({"y_true": labels, "y_pred": predictions})
        {"precision": 0.82}
    """
    
    def __init__(self, average: str = 'macro', zero_division: float = 0.0):
        self.average = average
        self.zero_division = zero_division
    
    def compute(self, data: Dict[str, Any]) -> Dict[str, Any]:
        y_true = data["y_true"]
        y_pred = data["y_pred"]
        labels = data.get("labels") or sorted(set(y_true + y_pred))
        
        precisions = {}
        supports = {}
        
        for label in labels:
            tp = sum(1 for t, p in zip(y_true, y_pred) if t == label and p == label)
            fp = sum(1 for t, p in zip(y_true, y_pred) if t != label and p == label)
            
            if tp + fp == 0:
                precisions[label] = self.zero_division
            else:
                precisions[label] = tp / (tp + fp)
            
            supports[label] = sum(1 for t in y_true if t == label)
        
        if self.average == 'macro':
            return {"precision": np.mean(list(precisions.values()))}
        elif self.average == 'micro':
            total_tp = sum(1 for t, p in zip(y_true, y_pred) if t == p)
            return {"precision": total_tp / len(y_pred) if y_pred else 0.0}
        elif self.average == 'weighted':
            total = sum(supports.values())
            weighted = sum(precisions[l] * supports[l] for l in labels) / total if total > 0 else 0.0
            return {"precision": weighted}
        else:
            return {"precision": precisions}


class Recall(Metric):
    """
    Classification Recall: Fraction of actual positives that are correctly predicted.
    
    For multi-class, supports micro, macro, and weighted averaging.
    
    Example:
        >>> metric = Recall(average='macro')
        >>> metric.compute({"y_true": labels, "y_pred": predictions})
        {"recall": 0.78}
    """
    
    def __init__(self, average: str = 'macro', zero_division: float = 0.0):
        self.average = average
        self.zero_division = zero_division
    
    def compute(self, data: Dict[str, Any]) -> Dict[str, Any]:
        y_true = data["y_true"]
        y_pred = data["y_pred"]
        labels = data.get("labels") or sorted(set(y_true + y_pred))
        
        recalls = {}
        supports = {}
        
        for label in labels:
            tp = sum(1 for t, p in zip(y_true, y_pred) if t == label and p == label)
            fn = sum(1 for t, p in zip(y_true, y_pred) if t == label and p != label)
            
            if tp + fn == 0:
                recalls[label] = self.zero_division
            else:
                recalls[label] = tp / (tp + fn)
            
            supports[label] = tp + fn
        
        if self.average == 'macro':
            return {"recall": np.mean(list(recalls.values()))}
        elif self.average == 'micro':
            total_tp = sum(1 for t, p in zip(y_true, y_pred) if t == p)
            return {"recall": total_tp / len(y_true) if y_true else 0.0}
        elif self.average == 'weighted':
            total = sum(supports.values())
            weighted = sum(recalls[l] * supports[l] for l in labels) / total if total > 0 else 0.0
            return {"recall": weighted}
        else:
            return {"recall": recalls}


class F1Score(Metric):
    """
    F1 Score: Harmonic mean of precision and recall.
    
    F1 = 2 * (precision * recall) / (precision + recall)
    
    Example:
        >>> metric = F1Score(average='macro')
        >>> metric.compute({"y_true": labels, "y_pred": predictions})
        {"f1": 0.80}
    """
    
    def __init__(self, average: str = 'macro', zero_division: float = 0.0):
        self.average = average
        self.zero_division = zero_division
        self._precision = Precision(average=None, zero_division=zero_division)
        self._recall = Recall(average=None, zero_division=zero_division)
    
    def compute(self, data: Dict[str, Any]) -> Dict[str, Any]:
        y_true = data["y_true"]
        y_pred = data["y_pred"]
        labels = data.get("labels") or sorted(set(y_true + y_pred))
        
        precisions = self._precision.compute(data)["precision"]
        recalls = self._recall.compute(data)["recall"]
        
        f1_scores = {}
        supports = {}
        
        for label in labels:
            p = precisions[label]
            r = recalls[label]
            
            if p + r == 0:
                f1_scores[label] = self.zero_division
            else:
                f1_scores[label] = 2 * (p * r) / (p + r)
            
            supports[label] = sum(1 for t in y_true if t == label)
        
        if self.average == 'macro':
            return {"f1": np.mean(list(f1_scores.values()))}
        elif self.average == 'micro':
            # Micro F1 = micro precision = micro recall = accuracy for multi-class
            total_tp = sum(1 for t, p in zip(y_true, y_pred) if t == p)
            return {"f1": total_tp / len(y_true) if y_true else 0.0}
        elif self.average == 'weighted':
            total = sum(supports.values())
            weighted = sum(f1_scores[l] * supports[l] for l in labels) / total if total > 0 else 0.0
            return {"f1": weighted}
        else:
            return {"f1": f1_scores}


class ConfusionMatrix(Metric):
    """
    Confusion Matrix: Cross-tabulation of true vs predicted labels.
    
    Returns matrix where entry [i,j] is count of samples with true label i
    predicted as label j.
    
    Example:
        >>> metric = ConfusionMatrix()
        >>> result = metric.compute({"y_true": [0,0,1,1], "y_pred": [0,1,0,1]})
        >>> result["confusion_matrix"]
        [[1, 1],
         [1, 1]]
    """
    
    def compute(self, data: Dict[str, Any]) -> Dict[str, Any]:
        y_true = data["y_true"]
        y_pred = data["y_pred"]
        labels = data.get("labels") or sorted(set(y_true + y_pred))
        
        label_to_idx = {l: i for i, l in enumerate(labels)}
        n_labels = len(labels)
        
        cm = np.zeros((n_labels, n_labels), dtype=np.int32)
        
        for t, p in zip(y_true, y_pred):
            if t in label_to_idx and p in label_to_idx:
                cm[label_to_idx[t], label_to_idx[p]] += 1
        
        return {
            "confusion_matrix": cm,
            "labels": labels
        }


class PerClassAccuracy(Metric):
    """
    Per-Class Accuracy: Accuracy computed separately for each class.
    
    Useful for detecting class imbalance issues where overall accuracy
    may hide poor performance on minority classes.
    
    Example:
        >>> metric = PerClassAccuracy()
        >>> metric.compute({"y_true": labels, "y_pred": predictions})
        {"class_accuracy": {"Cloudy": 0.85, "Clear": 0.92, "Rainy": 0.45}}
    """
    
    def compute(self, data: Dict[str, Any]) -> Dict[str, Any]:
        y_true = data["y_true"]
        y_pred = data["y_pred"]
        labels = data.get("labels") or sorted(set(y_true + y_pred))
        
        class_accuracy = {}
        class_support = {}
        
        for label in labels:
            indices = [i for i, t in enumerate(y_true) if t == label]
            if indices:
                correct = sum(1 for i in indices if y_pred[i] == label)
                class_accuracy[label] = correct / len(indices)
                class_support[label] = len(indices)
            else:
                class_accuracy[label] = 0.0
                class_support[label] = 0
        
        return {
            "class_accuracy": class_accuracy,
            "class_support": class_support
        }


class TopKAccuracy(Metric):
    """
    Top-K Accuracy: Fraction of samples where true label is in top-K predictions.
    
    Useful when model outputs confidence scores for multiple classes.
    
    Example:
        >>> metric = TopKAccuracy(k=3)
        >>> # y_pred_topk is list of top-k predicted labels per sample
        >>> metric.compute({"y_true": [0,1,2], "y_pred_topk": [[0,1,2], [2,1,3], [1,2,0]]})
        {"top_3_accuracy": 0.667}
    """
    
    def __init__(self, k: int = 5):
        self.k = k
    
    def compute(self, data: Dict[str, Any]) -> Dict[str, float]:
        y_true = data["y_true"]
        y_pred_topk = data["y_pred_topk"]  # List of lists
        
        if len(y_true) == 0:
            return {f"top_{self.k}_accuracy": 0.0}
        
        correct = sum(
            1 for true, preds in zip(y_true, y_pred_topk)
            if true in preds[:self.k]
        )
        
        return {f"top_{self.k}_accuracy": correct / len(y_true)}


class ClassImbalanceRatio(Metric):
    """
    Class Imbalance Ratio: Ratio of largest to smallest class.
    
    High ratios indicate significant class imbalance which may
    affect model training and evaluation.
    
    Example:
        >>> metric = ClassImbalanceRatio()
        >>> metric.compute({"y_true": [0,0,0,0,0,1]})
        {"imbalance_ratio": 5.0, "majority_class": 0, "minority_class": 1}
    """
    
    def compute(self, data: Dict[str, Any]) -> Dict[str, Any]:
        y_true = data["y_true"]
        
        counts = Counter(y_true)
        if len(counts) < 2:
            return {
                "imbalance_ratio": 1.0,
                "majority_class": list(counts.keys())[0] if counts else None,
                "minority_class": list(counts.keys())[0] if counts else None
            }
        
        max_count = max(counts.values())
        min_count = min(counts.values())
        majority_class = max(counts, key=counts.get)
        minority_class = min(counts, key=counts.get)
        
        return {
            "imbalance_ratio": max_count / min_count if min_count > 0 else float('inf'),
            "majority_class": majority_class,
            "minority_class": minority_class,
            "class_distribution": dict(counts)
        }


class PredictionDistribution(Metric):
    """
    Prediction Distribution: Distribution of predictions across classes.
    
    Compares predicted distribution to true distribution to detect
    prediction bias (e.g., model always predicting majority class).
    
    Example:
        >>> metric = PredictionDistribution()
        >>> metric.compute({"y_true": labels, "y_pred": predictions})
        {"prediction_distribution": {"Cloudy": 0.4, "Clear": 0.5, "Rainy": 0.1}}
    """
    
    def compute(self, data: Dict[str, Any]) -> Dict[str, Any]:
        y_true = data["y_true"]
        y_pred = data["y_pred"]
        labels = data.get("labels") or sorted(set(y_true + y_pred))
        
        true_counts = Counter(y_true)
        pred_counts = Counter(y_pred)
        total_true = len(y_true)
        total_pred = len(y_pred)
        
        true_dist = {l: true_counts.get(l, 0) / total_true for l in labels} if total_true > 0 else {}
        pred_dist = {l: pred_counts.get(l, 0) / total_pred for l in labels} if total_pred > 0 else {}
        
        # KL divergence from true to predicted (how different is prediction from truth)
        kl_divergence = 0.0
        for label in labels:
            p = true_dist.get(label, 0)
            q = pred_dist.get(label) or  1e-8  # Avoid log(0)
            if p > 0:
                print(f"p: {p} , q: {q}")
                kl_divergence += p * np.log(p / q)
        
        return {
            "true_distribution": true_dist,
            "prediction_distribution": pred_dist,
            "distribution_kl_divergence": kl_divergence
        }


class TopConfusions(Metric):
    """
    Top Confusions: Most common misclassification pairs.
    
    Identifies which class pairs are most often confused,
    useful for error analysis.
    
    Example:
        >>> metric = TopConfusions(top_n=5)
        >>> metric.compute({"y_true": labels, "y_pred": predictions})
        {"top_confusions": {"Clear->Cloudy": 15, "Rainy->Cloudy": 12, ...}}
    """
    
    def __init__(self, top_n: int = 10):
        self.top_n = top_n
    
    def compute(self, data: Dict[str, Any]) -> Dict[str, Any]:
        y_true = data["y_true"]
        y_pred = data["y_pred"]
        
        confusion_pairs = Counter()
        
        for t, p in zip(y_true, y_pred):
            if t != p:
                confusion_pairs[f"{t}->{p}"] += 1
        
        top_confusions = dict(confusion_pairs.most_common(self.top_n))
        
        return {
            "top_confusions": top_confusions,
            "total_errors": sum(confusion_pairs.values())
        }
