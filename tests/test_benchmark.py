"""
Tests for benchmark query generation and templates.
"""

import pytest
import pandas as pd
import numpy as np


class TestQueryTemplates:
    """Test query template functions."""
    
    def test_default_template(self):
        """default_template combines value and field."""
        from factor_pipeline.benchmark.templates import default_template
        
        result = default_template("category", "sunny")
        
        assert result == "sunny category"
    
    def test_weather_template(self):
        """Weather template formats correctly."""
        from factor_pipeline.benchmark.templates import QUERY_TEMPLATES
        
        result = QUERY_TEMPLATES["weather"]("Cloudy")
        
        assert result == "Cloudy weather"
    
    def test_environment_template(self):
        """Environment template formats correctly."""
        from factor_pipeline.benchmark.templates import QUERY_TEMPLATES
        
        result = QUERY_TEMPLATES["environment"]("Motorway A Road")
        
        assert result == "Motorway A Road Driving environment"
    
    def test_lighting_conditions_template(self):
        """Lighting conditions template formats correctly."""
        from factor_pipeline.benchmark.templates import QUERY_TEMPLATES
        
        result = QUERY_TEMPLATES["lighting_conditions"]("Bright sunny")
        
        assert result == "Natural Lighting Similar to Bright sunny"
    
    def test_traffic_density_template(self):
        """Traffic density template formats correctly."""
        from factor_pipeline.benchmark.templates import QUERY_TEMPLATES
        
        result = QUERY_TEMPLATES["traffic_density"]("moderate")
        
        assert result == "moderate traffic density"
    
    def test_road_surface_template_with_pipe(self):
        """Road surface template handles pipe-separated values."""
        from factor_pipeline.benchmark.templates import road_surface_template
        
        result = road_surface_template("wet|gravel")
        
        assert result == "wet gravel road surface"
    
    def test_road_surface_template_single_value(self):
        """Road surface template handles single values."""
        from factor_pipeline.benchmark.templates import road_surface_template
        
        result = road_surface_template("asphalt")
        
        assert result == "asphalt road surface"
    
    def test_weather_environment_template(self):
        """Weather environment template splits and formats."""
        from factor_pipeline.benchmark.templates import weather_environment_template
        
        result = weather_environment_template("Rainy_Country Road")
        
        assert result == "Rainy weather on a Country Road"
    
    def test_vehicle_count_template_sparse(self):
        """Vehicle count template returns sparse for low counts."""
        from factor_pipeline.benchmark.templates import vehicle_count_template
        
        template = vehicle_count_template("cars")
        
        assert template(1) == "sparse amount of cars"
        assert template(2) == "sparse amount of cars"
    
    def test_vehicle_count_template_moderate(self):
        """Vehicle count template returns moderate for medium counts."""
        from factor_pipeline.benchmark.templates import vehicle_count_template
        
        template = vehicle_count_template("trucks")
        
        assert template(3) == "moderate amount of trucks"
        assert template(8) == "moderate amount of trucks"
    
    def test_vehicle_count_template_dense(self):
        """Vehicle count template returns dense for high counts."""
        from factor_pipeline.benchmark.templates import vehicle_count_template
        
        template = vehicle_count_template("pedestrians")
        
        assert template(9) == "dense amount of pedestrians"
        assert template(100) == "dense amount of pedestrians"


class TestSemanticQueryBuilder:
    """Test SemanticQueryBuilderV1."""
    
    def test_build_single_field(self):
        """build() creates query from single field."""
        from factor_pipeline.benchmark.query_builder import SemanticQueryBuilderV1
        
        result = SemanticQueryBuilderV1.build({"weather": ["Cloudy"]})
        
        assert result.data == "Cloudy weather"
        assert result.meta == {"weather": ["Cloudy"]}
    
    def test_build_multiple_values(self):
        """build() joins multiple values with 'and'."""
        from factor_pipeline.benchmark.query_builder import SemanticQueryBuilderV1
        
        result = SemanticQueryBuilderV1.build({
            "weather": ["Cloudy"],
            "environment": ["Motorway A Road"]
        })
        
        assert "Cloudy weather" in result.data
        assert "Motorway A Road Driving environment" in result.data
        assert " and " in result.data
    
    def test_build_unknown_field_uses_default(self):
        """build() uses default template for unknown fields."""
        from factor_pipeline.benchmark.query_builder import SemanticQueryBuilderV1
        
        result = SemanticQueryBuilderV1.build({"unknown_field": ["value"]})
        
        assert result.data == "value unknown_field"


class TestCategoryQueryBuilder:
    """Test CategoryQueryBuilderV1."""
    
    def test_build_with_pipe(self):
        """build() replaces pipe with space."""
        from factor_pipeline.benchmark.query_builder import CategoryQueryBuilderV1
        
        result = CategoryQueryBuilderV1.build("wet|gravel|road")
        
        assert result == "wet gravel road"
    
    def test_build_with_underscore(self):
        """build() replaces underscore with space."""
        from factor_pipeline.benchmark.query_builder import CategoryQueryBuilderV1
        
        result = CategoryQueryBuilderV1.build("bright_sunny")
        
        assert result == "bright sunny"
    
    def test_build_simple_value(self):
        """build() returns simple values unchanged."""
        from factor_pipeline.benchmark.query_builder import CategoryQueryBuilderV1
        
        result = CategoryQueryBuilderV1.build("cloudy")
        
        assert result == "cloudy"
    
    def test_build_strips_whitespace(self):
        """build() strips leading/trailing whitespace."""
        from factor_pipeline.benchmark.query_builder import CategoryQueryBuilderV1
        
        result = CategoryQueryBuilderV1.build("  wet|road  ")
        
        assert result == "wet road"


class TestBenchmarkModels:
    """Test benchmark data models."""
    
    def test_sem_query_dataclass(self):
        """SemQuery stores data and meta."""
        from factor_pipeline.benchmark.models import SemQuery
        
        query = SemQuery(
            data="test query",
            meta={"field": ["value"]}
        )
        
        assert query.data == "test query"
        assert query.meta == {"field": ["value"]}
    
    def test_retrieval_run_dataclass(self):
        """RetrievalRun stores model name and results."""
        from factor_pipeline.benchmark.models import RetrievalRun
        
        run = RetrievalRun(
            model_name="dino_v3",
            query_results=["result1", "result2"]
        )
        
        assert run.model_name == "dino_v3"
        assert len(run.query_results) == 2
    
    def test_benchmark_run_dataclass(self):
        """BenchmarkRun stores multiple result types."""
        from factor_pipeline.benchmark.models import BenchmarkRun
        
        run = BenchmarkRun(
            model_name="clip",
            retrieval={"p@1": 0.8},
            classification=None,
            bias=None
        )
        
        assert run.model_name == "clip"
        assert run.retrieval == {"p@1": 0.8}
        assert run.classification is None


class TestBenchmarkConstants:
    """Test benchmark constants."""
    
    def test_classes_is_list(self):
        """CLASSES is a non-empty list of strings."""
        from factor_pipeline.benchmark.constants import CLASSES
        
        assert isinstance(CLASSES, list)
        assert len(CLASSES) > 0
        assert all(isinstance(c, str) for c in CLASSES)
    
    def test_count_bins_structure(self):
        """COUNT_BINS has correct structure."""
        from factor_pipeline.benchmark.constants import COUNT_BINS
        
        assert isinstance(COUNT_BINS, list)
        for threshold, label in COUNT_BINS:
            assert isinstance(threshold, int)
            assert isinstance(label, str)
    
    def test_default_density_is_string(self):
        """DEFAULT_DENSITY is a string."""
        from factor_pipeline.benchmark.constants import DEFAULT_DENSITY
        
        assert isinstance(DEFAULT_DENSITY, str)
        assert DEFAULT_DENSITY == "dense"
