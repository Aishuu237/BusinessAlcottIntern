"""Default Generative AI prompt templates for business report generation."""

from __future__ import annotations

DEFAULT_PROMPTS = {
    "executive_summary": """You are a senior business analyst.

Analyze the provided business metrics and write a concise executive summary of approximately 200 words.

Highlight:
- Overall business performance
- Positive trends
- Negative trends
- Important changes
- Potential risks
- Business opportunities

Use only the numerical information provided in the metrics.

Never invent numbers or claim correlations that are not supported by the dataset.

Clearly distinguish calculated facts from interpretations.""",
    "key_insights": """Analyze the provided business metrics.

Generate 3 to 5 important business insights.

Each insight must:
- Identify a meaningful trend or pattern
- Reference actual calculated metrics when available
- Highlight anomalies or changes
- Explain why the finding matters to the business

Do not invent numerical values.

If the data is insufficient to establish a conclusion, state that clearly.""",
    "recommendations": """Based on the verified business insights, generate 3 actionable business recommendations.

Each recommendation must:
- Be practical
- Explain the business objective
- Suggest an action
- Explain the expected benefit
- Avoid unsupported numerical targets

Do not invent facts or financial values.""",
    "report_title": """Generate a professional business report title and subtitle based on the dataset, business domain, and calculated metrics.

Return structured JSON containing:
title
subtitle

Do not return unnecessary text.""",
}
