"""
ClearML experiment tracking wrapper for factor_pipeline.

Provides a unified interface for logging experiments, hyperparameters,
metrics, and artifacts to ClearML server.

Usage:
    from factor_pipeline.tracking import ExperimentTracker
    
    # Initialize tracker
    tracker = ExperimentTracker(
        project_name="EmbeddingAnalysis",
        task_name="DINO Benchmark",
        tags=["dino", "benchmark", "v1"]
    )
    
    # Log hyperparameters
    tracker.log_hyperparameters({
        "model": "dinov2_vitb14",
        "batch_size": 32,
        "num_samples": 10000
    })
    
    # Log metrics
    tracker.log_metric("accuracy", 0.95, step=1)
    tracker.log_metrics({"precision": 0.92, "recall": 0.88}, step=1)
    
    # Log artifacts
    tracker.log_artifact("embeddings", embeddings_array)
    tracker.log_figure("tsne_plot", fig)
    
    # Finish experiment
    tracker.finish()
"""

from __future__ import annotations

import logging
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import numpy as np

logger = logging.getLogger(__name__)

# Global tracker instance for convenience
_global_tracker: ExperimentTracker | None = None


class ExperimentTracker:
    """
    ClearML experiment tracking wrapper.
    
    Provides a clean interface for tracking experiments with ClearML,
    with automatic fallback to local logging if ClearML is unavailable.
    
    Attributes:
        project_name: Name of the ClearML project
        task_name: Name of the specific task/experiment
        task: The underlying ClearML Task object
    """
    ENABLED = True

    def __init__(
        self,
        project_name: str,
        task_name: str,
        tags: list[str] | None = None,
        reuse_last_task_id: bool = False,
        continue_last_task: bool = False,
        output_uri: str | None = None,
        auto_connect_frameworks: bool = True,
        auto_connect_arg_parser: bool = True,
        enabled: bool | None = None,
    ) -> None:
        """
        Initialize an experiment tracker.
        
        Args:
            project_name: Name of the project in ClearML
            task_name: Name of this specific experiment/task
            tags: Optional list of tags for the experiment
            reuse_last_task_id: If True, reuse the last task with same name
            continue_last_task: If True, continue from the last task
            output_uri: URI for storing artifacts (default: ClearML file server)
            auto_connect_frameworks: Auto-log from PyTorch, TensorFlow, etc.
            auto_connect_arg_parser: Auto-log argparse arguments
        """
        self.project_name = project_name
        self.task_name = task_name
        self.tags = tags or []
        self._task = None
        self._logger = None
        self._enabled = ExperimentTracker.ENABLED if enabled is None else enabled
        if not self._enabled:
            return

        try:
            from clearml import Task
            
            self._task = Task.init(
                project_name=project_name,
                task_name=task_name,
                tags=self.tags,
                reuse_last_task_id=reuse_last_task_id,
                continue_last_task=continue_last_task,
                output_uri=output_uri,
                auto_connect_frameworks=auto_connect_frameworks,
                auto_connect_arg_parser=auto_connect_arg_parser,
            )
            self._logger = self._task.get_logger()
            logger.info(f"ClearML task initialized: {project_name}/{task_name}")
            
        except ImportError:
            logger.warning(
                "ClearML not installed. Install with: pip install clearml"
            )
            self._enabled = False
            
        except Exception as e:
            logger.warning(f"Failed to initialize ClearML task: {e}")
            logger.warning("Continuing without experiment tracking")
            self._enabled = False
    
    @property
    def task(self):
        """Return the underlying ClearML Task object."""
        return self._task
    
    @property
    def enabled(self) -> bool:
        """Return whether tracking is enabled."""
        return self._enabled and self._task is not None
    
    @property
    def task_id(self) -> str | None:
        """Return the ClearML task ID."""
        if self._task:
            return self._task.id
        return None
    
    @property
    def task_url(self) -> str | None:
        """Return the URL to view this task in ClearML web UI."""
        if self._task:
            return self._task.get_output_log_web_page()
        return None
    
    def log_hyperparameters(self, params: dict[str, Any]) -> None:
        """
        Log hyperparameters for the experiment.
        
        Args:
            params: Dictionary of hyperparameter names and values
        """
        if not self.enabled:
            logger.debug(f"Hyperparameters (not tracked): {params}")
            return
            
        self._task.connect(params)
        logger.debug(f"Logged hyperparameters: {list(params.keys())}")
    
    def log_metric(
        self,
        name: str,
        value: float,
        step: int | None = None,
        series: str | None = None,
    ) -> None:
        """
        Log a single metric value.
        
        Args:
            name: Name of the metric
            value: Metric value
            step: Optional step/iteration number
            series: Optional series name for grouping metrics
        """
        if not self.enabled:
            logger.debug(f"Metric (not tracked): {name}={value}")
            return
            
        title = series or "metrics"
        if isinstance(value, (int, float)):
            self._logger.report_scalar(
                title=title,
                series=str(name),
                value=value,
                iteration=step or 0,
            )
        elif isinstance(value , str):
            self._logger.report_text(
                f"{name} : {value}"
            )
        elif isinstance(value, dict):
            self.log_metrics(value, series=series)
    
    def log_metrics(
        self,
        metrics: dict[str, float],
        step: int | None = None,
        series: str | None = None,
    ) -> None:
        """
        Log multiple metrics at once.
        
        Args:
            metrics: Dictionary of metric names and values
            step: Optional step/iteration number
            series: Optional series name for grouping
        """
        for name, value in metrics.items():
            self.log_metric(name, value, step=step, series=series)
    
    def log_text(self, name: str, text: str) -> None:
        """
        Log text content (e.g., model summary, config).
        
        Args:
            name: Name/title for the text
            text: Text content to log
        """
        if not self.enabled:
            logger.debug(f"Text (not tracked): {name}")
            return
            
        self._logger.report_text(text, print_console=False)
    
    def log_figure(
        self,
        name: str,
        figure: Any,
        step: int | None = None,
        series: str | None = None,
    ) -> None:
        """
        Log a matplotlib figure.
        
        Args:
            name: Name of the figure
            figure: Matplotlib figure object
            step: Optional step/iteration number
            series: Optional series name
        """
        if not self.enabled:
            logger.debug(f"Figure (not tracked): {name}")
            return
            
        title = series or "plots"
        self._logger.report_matplotlib_figure(
            title=title,
            series=name,
            figure=figure,
            iteration=step or 0,
        )
    
    def log_image(
        self,
        name: str,
        image: np.ndarray | str | Path,
        step: int | None = None,
        series: str | None = None,
    ) -> None:
        """
        Log an image (numpy array or file path).
        
        Args:
            name: Name of the image
            image: Numpy array (H,W,C) or path to image file
            step: Optional step/iteration number
            series: Optional series name
        """
        if not self.enabled:
            logger.debug(f"Image (not tracked): {name}")
            return
            
        title = series or "images"
        
        if isinstance(image, (str, Path)):
            self._logger.report_image(
                title=title,
                series=name,
                local_path=str(image),
                iteration=step or 0,
            )
        else:
            self._logger.report_image(
                title=title,
                series=name,
                image=image,
                iteration=step or 0,
            )
    
    def log_artifact(
        self,
        name: str,
        artifact: Any,
        artifact_type: str | None = None,
    ) -> None:
        """
        Log an artifact (numpy array, dataframe, model, etc.).
        
        Args:
            name: Name of the artifact
            artifact: The artifact object to store
            artifact_type: Optional type hint ('numpy', 'pandas', 'pickle')
        """
        if not self.enabled:
            logger.debug(f"Artifact (not tracked): {name}")
            return
        
        if artifact_type == "numpy" or isinstance(artifact, np.ndarray):
            self._task.upload_artifact(name=name, artifact_object=artifact)
        elif artifact_type == "pandas":
            self._task.upload_artifact(name=name, artifact_object=artifact)
        else:
            self._task.upload_artifact(name=name, artifact_object=artifact)
            
        logger.debug(f"Uploaded artifact: {name}")
    
    def log_model(
        self,
        name: str,
        model_path: str | Path,
        framework: str | None = None,
    ) -> None:
        """
        Log a trained model file.
        
        Args:
            name: Name for the model
            model_path: Path to the model file
            framework: Framework name (pytorch, tensorflow, etc.)
        """
        if not self.enabled:
            logger.debug(f"Model (not tracked): {name}")
            return
            
        from clearml import OutputModel
        
        output_model = OutputModel(task=self._task, framework=framework)
        output_model.update_weights(str(model_path))
        logger.debug(f"Uploaded model: {name}")
    
    def log_table(
        self,
        name: str,
        data: dict | list | Any,
        series: str | None = None,
        step: int | None = None,
    ) -> None:
        """
        Log tabular data.
        
        Args:
            name: Name of the table
            data: Data as dict, list, or pandas DataFrame
            series: Optional series name
            step: Optional step/iteration number
        """
        if not self.enabled:
            logger.debug(f"Table (not tracked): {name}")
            return
            
        title = series or "tables"
        self._logger.report_table(
            title=title,
            series=name,
            table_plot=data,
            iteration=step or 0,
        )
    
    def log_histogram(
        self,
        name: str,
        values: np.ndarray | list,
        step: int | None = None,
        series: str | None = None,
        bins: int = 50,
    ) -> None:
        """
        Log a histogram of values.
        
        Args:
            name: Name of the histogram
            values: Array of values to plot
            step: Optional step/iteration number
            series: Optional series name
            bins: Number of histogram bins
        """
        if not self.enabled:
            logger.debug(f"Histogram (not tracked): {name}")
            return
            
        title = series or "histograms"
        self._logger.report_histogram(
            title=title,
            series=name,
            values=values,
            iteration=step or 0,
            xaxis="value",
            yaxis="count",
        )
    
    def log_confusion_matrix(
        self,
        name: str,
        matrix: np.ndarray,
        labels: list[str] | None = None,
        step: int | None = None,
        series: str | None = None,
    ) -> None:
        """
        Log a confusion matrix.
        
        Args:
            name: Name of the confusion matrix
            matrix: 2D numpy array of the confusion matrix
            labels: Optional list of class labels
            step: Optional step/iteration number
            series: Optional series name
        """
        if not self.enabled:
            logger.debug(f"Confusion matrix (not tracked): {name}")
            return
            
        title = series or "confusion_matrices"
        self._logger.report_confusion_matrix(
            title=title,
            series=name,
            matrix=matrix,
            xlabels=labels,
            ylabels=labels,
            iteration=step or 0,
        )
    
    def set_status(self, status: str, message: str | None = None) -> None:
        """
        Set the task status.
        
        Args:
            status: Status string ('completed', 'failed', 'stopped')
            message: Optional status message
        """
        if not self.enabled:
            return
            
        if status == "completed":
            self._task.mark_completed()
        elif status == "failed":
            self._task.mark_failed(status_message=message)
        elif status == "stopped":
            self._task.mark_stopped(status_message=message)
    
    def add_tags(self, tags: list[str]) -> None:
        """Add tags to the experiment."""
        if not self.enabled:
            return
        self._task.add_tags(tags)
        self.tags.extend(tags)
    
    def finish(self, status: str = "completed") -> None:
        """
        Finish the experiment and close the task.
        
        Args:
            status: Final status ('completed', 'failed', 'stopped')
        """
        if not self.enabled:
            logger.info("Experiment finished (tracking disabled)")
            return
            
        self.set_status(status)
        self._task.close()
        logger.info(f"Experiment finished: {self.task_url}")
    
    def __enter__(self) -> "ExperimentTracker":
        """Context manager entry."""
        return self
    
    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        """Context manager exit - finish with appropriate status."""
        if exc_type is not None:
            self.finish(status="failed")
        else:
            self.finish(status="completed")


def get_tracker() -> ExperimentTracker | None:
    """Get the global tracker instance."""
    return _global_tracker


def set_tracker(tracker: ExperimentTracker) -> None:
    """Set the global tracker instance."""
    global _global_tracker
    _global_tracker = tracker


@contextmanager
def track_experiment(
    project_name: str,
    task_name: str,
    tags: list[str] | None = None,
    **kwargs,
):
    """
    Context manager for experiment tracking.
    
    Usage:
        with track_experiment("MyProject", "experiment_1") as tracker:
            tracker.log_hyperparameters({"lr": 0.001})
            # ... run experiment ...
            tracker.log_metrics({"accuracy": 0.95})
    
    Args:
        project_name: Name of the ClearML project
        task_name: Name of the experiment
        tags: Optional list of tags
        **kwargs: Additional arguments passed to ExperimentTracker
        
    Yields:
        ExperimentTracker instance
    """
    tracker = ExperimentTracker(
        project_name=project_name,
        task_name=task_name,
        tags=tags,
        **kwargs,
    )
    set_tracker(tracker)
    
    try:
        yield tracker
    except Exception as e:
        tracker.finish(status=f"failed with {e}")
        raise
    else:
        tracker.finish(status="completed")
    finally:
        set_tracker(None)
