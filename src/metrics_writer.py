"""Write the comparison metrics as YAML.

This module is imported by the experiment. It is not run directly.
"""

from pathlib import Path

from code.src.contracts import BaseMetricsWriter
from code.src.records import MetricReport, MetricsWriteRequest, MetricsWriteResult


def format_seconds(value: float) -> str:
    """Format a duration for the metrics file.

    Args:
        value (float): Seconds, or a negative number when the duration was not measured.

    Returns:
        str: Three-decimal seconds, or not_measured.
    """

    if value < 0.0:
        return "not_measured"
    return format(value, ".3f")


def format_report(report: MetricReport) -> list:
    """Format one report as YAML lines.

    Args:
        report (MetricReport): Scores for one model.

    Returns:
        list: YAML lines, indented under a sequence item.
    """

    return [
        "  - model_name: " + report.model_name,
        "    precision: " + format(report.precision, ".6f"),
        "    recall: " + format(report.recall, ".6f"),
        "    f1: " + format(report.f1, ".6f"),
        "    diversity: " + format(report.diversity, ".6f"),
        "    rmse: " + format(report.rmse, ".6f"),
        "    mae: " + format(report.mae, ".6f"),
        "    ranked_user_count: " + str(report.ranked_user_count),
        "    relevant_user_count: " + str(report.relevant_user_count),
        "    test_count: " + str(report.test_count),
        "    neighbor_seconds: " + format_seconds(report.neighbor_seconds),
        "    model_seconds: " + format_seconds(report.model_seconds),
    ]


class YamlMetricsWriter(BaseMetricsWriter):
    """Stores metric reports in one YAML file.

    Instance attributes:
        name (str): Writer name, inherited from BaseMetricsWriter.
    """

    def run(self, request: MetricsWriteRequest) -> MetricsWriteResult:
        """Write every report under a models sequence.

        Args:
            request (MetricsWriteRequest): Destination and reports.

        Returns:
            MetricsWriteResult: Path and how many reports were written.
        """

        lines = ["models:"]
        for report in request.reports:
            lines.extend(format_report(report))
        destination = Path(request.destination)
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_text("\n".join(lines) + "\n", encoding="utf-8")
        return MetricsWriteResult(metrics_file=destination.as_posix(), model_count=len(tuple(request.reports)))
