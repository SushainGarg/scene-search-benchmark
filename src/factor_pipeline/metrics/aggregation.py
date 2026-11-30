"""
Aggregation utilities for combining metrics across queries, runs, and experiments.

Bootstrap confidence intervals, cross-run ranking, paired significance tests
and latency percentiles.
"""

from typing import Dict, Any
import numpy as np

from .base import Metric


class BootstrapConfidenceInterval(Metric):
    """
    Bootstrap Confidence Interval: Estimate confidence intervals via resampling.
    
    Useful for understanding reliability of aggregate metrics.
    
    Example:
        >>> metric = BootstrapConfidenceInterval(n_bootstrap=1000)
        >>> metric.compute({"values": precision_scores})
        {"mean": 0.75, "ci_lower": 0.68, "ci_upper": 0.82}
    """
    
    def __init__(self, n_bootstrap: int = 1000, confidence: float = 0.95):
        self.n_bootstrap = n_bootstrap
        self.confidence = confidence
    
    def compute(self, data: Dict[str, Any]) -> Dict[str, float]:
        values = np.array(data["values"])
        
        if len(values) < 2:
            return {
                "mean": float(values.mean()) if len(values) > 0 else 0.0,
                "ci_lower": float(values.mean()) if len(values) > 0 else 0.0,
                "ci_upper": float(values.mean()) if len(values) > 0 else 0.0
            }
        
        # Bootstrap resampling
        rng = np.random.default_rng(0)
        bootstrap_means = []
        for _ in range(self.n_bootstrap):
            sample = rng.choice(values, size=len(values), replace=True)
            bootstrap_means.append(sample.mean())
        
        bootstrap_means = np.array(bootstrap_means)
        
        # Confidence interval
        alpha = 1 - self.confidence
        ci_lower = np.percentile(bootstrap_means, alpha / 2 * 100)
        ci_upper = np.percentile(bootstrap_means, (1 - alpha / 2) * 100)
        
        return {
            "mean": float(values.mean()),
            "std": float(values.std()),
            "ci_lower": float(ci_lower),
            "ci_upper": float(ci_upper),
            "confidence": self.confidence
        }


class CrossRunComparison(Metric):
    """
    Cross-Run Comparison: Compare metrics across multiple experiment runs.
    
    Useful for comparing different models or configurations.
    
    Example:
        >>> comparator = CrossRunComparison()
        >>> comparator.compute({
        ...     "runs": {
        ...         "DINO": {"map": 0.65, "mrr": 0.72},
        ...         "CLIP": {"map": 0.71, "mrr": 0.78}
        ...     }
        ... })
    """
    
    def compute(self, data: Dict[str, Any]) -> Dict[str, Any]:
        runs = data["runs"]  # Dict[run_name, Dict[metric, value]]
        
        if not runs:
            return {}
        
        # Get all metrics
        all_metrics = set()
        for run_metrics in runs.values():
            all_metrics.update(run_metrics.keys())
        
        # Build comparison
        comparison = {}
        rankings = {}
        
        for metric in all_metrics:
            values = {
                run_name: run_metrics.get(metric)
                for run_name, run_metrics in runs.items()
                if metric in run_metrics
            }
            
            if values:
                # Best run for this metric
                best_run = max(values, key=values.get)
                worst_run = min(values, key=values.get)
                
                comparison[metric] = {
                    "values": values,
                    "best": best_run,
                    "worst": worst_run,
                    "range": values[best_run] - values[worst_run],
                    "mean": np.mean(list(values.values())),
                    "std": np.std(list(values.values()))
                }
                
                # Track rankings
                sorted_runs = sorted(values.keys(), key=lambda x: values[x], reverse=True)
                for rank, run in enumerate(sorted_runs, 1):
                    if run not in rankings:
                        rankings[run] = []
                    rankings[run].append(rank)
        
        # Compute average rank per run
        avg_rankings = {
            run: np.mean(ranks) 
            for run, ranks in rankings.items()
        }
        
        return {
            "comparison": comparison,
            "average_rankings": avg_rankings,
            "overall_best": min(avg_rankings, key=avg_rankings.get) if avg_rankings else None
        }


class StatisticalSignificance(Metric):
    """
    Statistical Significance: Test if difference between runs is significant.
    
    Uses paired t-test or Wilcoxon signed-rank test.
    
    Example:
        >>> test = StatisticalSignificance()
        >>> test.compute({
        ...     "run_a_values": [0.8, 0.7, 0.9, 0.75],
        ...     "run_b_values": [0.85, 0.72, 0.88, 0.80]
        ... })
        {"p_value": 0.23, "significant": False}
    """
    
    def __init__(self, alpha: float = 0.05, test: str = "wilcoxon"):
        self.alpha = alpha
        self.test = test
    
    def compute(self, data: Dict[str, Any]) -> Dict[str, Any]:
        values_a = np.array(data["run_a_values"])
        values_b = np.array(data["run_b_values"])
        
        if len(values_a) != len(values_b):
            return {"error": "Arrays must have same length for paired test"}
        
        if len(values_a) < 3:
            return {"error": "Need at least 3 samples for significance test"}
        
        from scipy import stats
        
        if self.test == "wilcoxon":
            # Non-parametric
            try:
                statistic, p_value = stats.wilcoxon(values_a, values_b)
            except ValueError:
                # All differences are zero
                p_value = 1.0
                statistic = 0
        else:
            # Paired t-test
            statistic, p_value = stats.ttest_rel(values_a, values_b)
        
        mean_diff = float(np.mean(values_a - values_b))
        
        return {
            "p_value": float(p_value),
            "significant": p_value < self.alpha,
            "test_statistic": float(statistic),
            "mean_difference": mean_diff,
            "alpha": self.alpha,
            "test": self.test,
            "run_a_mean": float(values_a.mean()),
            "run_b_mean": float(values_b.mean())
        }


class LatencyMetrics(Metric):
    """
    Latency Metrics: Aggregate query latency statistics.
    
    For production readiness evaluation.
    
    Example:
        >>> metric = LatencyMetrics()
        >>> metric.compute({"latencies_ms": [12, 15, 18, 25, 100]})
        {"mean_latency_ms": 34, "p95_latency_ms": 100, "throughput_qps": 29.4}
    """
    
    def compute(self, data: Dict[str, Any]) -> Dict[str, float]:
        latencies = np.array(data["latencies_ms"])
        
        if len(latencies) == 0:
            return {"mean_latency_ms": 0.0, "throughput_qps": 0.0}
        
        return {
            "mean_latency_ms": float(np.mean(latencies)),
            "std_latency_ms": float(np.std(latencies)),
            "min_latency_ms": float(np.min(latencies)),
            "max_latency_ms": float(np.max(latencies)),
            "p50_latency_ms": float(np.percentile(latencies, 50)),
            "p90_latency_ms": float(np.percentile(latencies, 90)),
            "p95_latency_ms": float(np.percentile(latencies, 95)),
            "p99_latency_ms": float(np.percentile(latencies, 99)),
            "throughput_qps": float(1000.0 / np.mean(latencies)) if np.mean(latencies) > 0 else 0.0
        }


