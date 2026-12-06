"""Generative AI report engine using LangChain + OpenAI with transparent fallback."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from langchain_core.messages import HumanMessage, SystemMessage
from langchain_openai import ChatOpenAI

from config.prompts import DEFAULT_PROMPTS
from config.settings import OPENAI_MODEL, OPENAI_TEMPERATURE, OPENAI_TIMEOUT_SECONDS, get_openai_api_key
from modules.audit_logger import log_genai_event
from modules.recommendation_engine import (
    build_verified_facts_digest,
    generate_fallback_executive_summary,
    generate_fallback_insights,
    generate_fallback_recommendations,
    generate_fallback_title_subtitle,
)


@dataclass
class AIGenerationResult:
    """Structured result for any AI narrative step."""

    content: Any
    mode: str  # "openai" or "fallback"
    model_name: str
    error_message: str = ""
    token_usage: Dict[str, Any] = field(default_factory=dict)


class AIReportGenerator:
    """Generates executive narratives via ChatOpenAI with graceful statistical fallback."""

    def __init__(
        self,
        model_name: Optional[str] = None,
        temperature: float = OPENAI_TEMPERATURE,
        timeout: int = OPENAI_TIMEOUT_SECONDS,
        prompt_overrides: Optional[Dict[str, str]] = None,
    ) -> None:
        self.model_name = model_name or OPENAI_MODEL
        self.temperature = temperature
        self.timeout = timeout
        self.prompts = {**DEFAULT_PROMPTS, **(prompt_overrides or {})}

    def _get_llm(self) -> Optional[ChatOpenAI]:
        """Instantiate ChatOpenAI if an API key is configured; otherwise return None."""
        api_key = get_openai_api_key()
        if not api_key or api_key == "your_openai_api_key_here":
            return None
        return ChatOpenAI(
            model=self.model_name,
            temperature=self.temperature,
            timeout=self.timeout,
            max_retries=1,
            api_key=api_key,
        )

    def _invoke_llm(
        self,
        report_id: str,
        prompt_category: str,
        system_prompt: str,
        user_payload: str,
    ) -> tuple[Optional[str], Dict[str, Any], str]:
        """Invoke ChatOpenAI and log outcome to logs/genai_log.csv."""
        llm = self._get_llm()
        if llm is None:
            err = "OPENAI_API_KEY is missing or unconfigured. Using rule-based statistical fallback."
            log_genai_event(
                report_id=report_id,
                prompt_category=prompt_category,
                model_name=self.model_name,
                generation_status="FALLBACK_NO_API_KEY",
                token_usage="",
                ai_output="",
                error_details=err,
            )
            return None, {}, err

        try:
            response = llm.invoke(
                [
                    SystemMessage(content=system_prompt),
                    HumanMessage(content=user_payload),
                ]
            )
            text = (response.content or "").strip()
            if not text:
                raise ValueError("Received an empty response from the language model.")

            usage_meta = getattr(response, "usage_metadata", None) or {}
            if not usage_meta and hasattr(response, "response_metadata"):
                usage_meta = response.response_metadata.get("token_usage", {}) or {}

            log_genai_event(
                report_id=report_id,
                prompt_category=prompt_category,
                model_name=self.model_name,
                generation_status="SUCCESS",
                token_usage=json.dumps(usage_meta) if usage_meta else "",
                ai_output=text,
                error_details="",
            )
            return text, usage_meta, ""

        except Exception as exc:
            err_msg = f"{type(exc).__name__}: {str(exc)}"
            log_genai_event(
                report_id=report_id,
                prompt_category=prompt_category,
                model_name=self.model_name,
                generation_status="ERROR_FALLBACK",
                token_usage="",
                ai_output="",
                error_details=err_msg,
            )
            return None, {}, err_msg

    def generate_executive_summary(
        self,
        metrics: Dict[str, Any],
        profile: Dict[str, Any],
        dataset_name: str,
        report_id: str = "PREVIEW",
    ) -> AIGenerationResult:
        """A. Generate Executive Summary (~200 words) grounded strictly in metrics."""
        facts = build_verified_facts_digest(metrics, profile, dataset_name)
        payload = f"Verified Business Metrics JSON:\n{json.dumps(facts, indent=2)}"
        text, usage, err = self._invoke_llm(
            report_id=report_id,
            prompt_category="executive_summary",
            system_prompt=self.prompts["executive_summary"],
            user_payload=payload,
        )
        if text:
            return AIGenerationResult(
                content=text,
                mode="openai",
                model_name=self.model_name,
                token_usage=usage,
            )

        fallback_text = generate_fallback_executive_summary(metrics, profile, dataset_name)
        return AIGenerationResult(
            content=fallback_text,
            mode="fallback",
            model_name="rule-based-statistical-fallback",
            error_message=err,
        )

    def generate_key_insights(
        self,
        metrics: Dict[str, Any],
        profile: Dict[str, Any],
        dataset_name: str,
        report_id: str = "PREVIEW",
    ) -> AIGenerationResult:
        """B. Generate 3 to 5 Key Business Insights."""
        facts = build_verified_facts_digest(metrics, profile, dataset_name)
        system_prompt = (
            self.prompts["key_insights"]
            + '\n\nReturn a JSON array of 3 to 5 insight strings: ["insight 1", "insight 2", ...].'
        )
        payload = f"Verified Business Metrics JSON:\n{json.dumps(facts, indent=2)}"
        text, usage, err = self._invoke_llm(
            report_id=report_id,
            prompt_category="key_insights",
            system_prompt=system_prompt,
            user_payload=payload,
        )
        if text:
            parsed = _parse_json_list(text)
            if parsed:
                return AIGenerationResult(
                    content=parsed[:5],
                    mode="openai",
                    model_name=self.model_name,
                    token_usage=usage,
                )
            # Graceful line splitting if LLM returned bulleted markdown instead of JSON
            bullets = _parse_bullet_lines(text)
            if len(bullets) >= 2:
                return AIGenerationResult(
                    content=bullets[:5],
                    mode="openai",
                    model_name=self.model_name,
                    token_usage=usage,
                )
            err = "Invalid LLM response structure for key insights; reverting to verified fallback."

        fallback_insights = generate_fallback_insights(metrics)
        return AIGenerationResult(
            content=fallback_insights,
            mode="fallback",
            model_name="rule-based-statistical-fallback",
            error_message=err,
        )

    def generate_recommendations(
        self,
        insights: List[str],
        metrics: Dict[str, Any],
        profile: Dict[str, Any],
        dataset_name: str,
        report_id: str = "PREVIEW",
    ) -> AIGenerationResult:
        """C. Generate 3 actionable Business Recommendations."""
        facts = build_verified_facts_digest(metrics, profile, dataset_name)
        system_prompt = (
            self.prompts["recommendations"]
            + '\n\nReturn a JSON array of exactly 3 objects, each with keys: "title", "objective", "action", "expected_benefit".'
        )
        payload = (
            f"Verified Insights:\n{json.dumps(insights, indent=2)}\n\n"
            f"Verified Business Metrics:\n{json.dumps(facts, indent=2)}"
        )
        text, usage, err = self._invoke_llm(
            report_id=report_id,
            prompt_category="recommendations",
            system_prompt=system_prompt,
            user_payload=payload,
        )
        if text:
            parsed = _parse_recommendations_json(text)
            if parsed:
                return AIGenerationResult(
                    content=parsed[:3],
                    mode="openai",
                    model_name=self.model_name,
                    token_usage=usage,
                )
            err = "Invalid LLM response JSON for recommendations; reverting to verified fallback."

        fallback_recs = generate_fallback_recommendations(insights, metrics)
        return AIGenerationResult(
            content=fallback_recs,
            mode="fallback",
            model_name="rule-based-statistical-fallback",
            error_message=err,
        )

    def generate_report_title_subtitle(
        self,
        metrics: Dict[str, Any],
        profile: Dict[str, Any],
        dataset_name: str,
        report_id: str = "PREVIEW",
    ) -> AIGenerationResult:
        """D & E. Generate structured JSON with Report Title and Subtitle."""
        facts = build_verified_facts_digest(metrics, profile, dataset_name)
        payload = f"Dataset & Calculated Metrics:\n{json.dumps(facts, indent=2)}"
        text, usage, err = self._invoke_llm(
            report_id=report_id,
            prompt_category="report_title",
            system_prompt=self.prompts["report_title"],
            user_payload=payload,
        )
        if text:
            obj = _parse_json_object(text)
            if obj and obj.get("title") and obj.get("subtitle"):
                return AIGenerationResult(
                    content={"title": str(obj["title"]).strip(), "subtitle": str(obj["subtitle"]).strip()},
                    mode="openai",
                    model_name=self.model_name,
                    token_usage=usage,
                )
            err = "LLM response did not contain valid JSON with 'title' and 'subtitle'."

        fallback_meta = generate_fallback_title_subtitle(dataset_name, metrics)
        return AIGenerationResult(
            content=fallback_meta,
            mode="fallback",
            model_name="rule-based-statistical-fallback",
            error_message=err,
        )


def _strip_code_fences(raw: str) -> str:
    """Remove ```json ... ``` markdown fences if present."""
    cleaned = raw.strip()
    cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"\s*```$", "", cleaned)
    return cleaned.strip()


def _parse_json_object(raw: str) -> Optional[Dict[str, Any]]:
    """Safely extract and parse a JSON object from LLM text."""
    cleaned = _strip_code_fences(raw)
    try:
        val = json.loads(cleaned)
        return val if isinstance(val, dict) else None
    except Exception:
        match = re.search(r"\{.*\}", cleaned, flags=re.DOTALL)
        if match:
            try:
                val = json.loads(match.group(0))
                return val if isinstance(val, dict) else None
            except Exception:
                return None
    return None


def _parse_json_list(raw: str) -> Optional[List[str]]:
    """Safely extract a JSON list of insight strings."""
    cleaned = _strip_code_fences(raw)
    try:
        val = json.loads(cleaned)
        if isinstance(val, list) and all(isinstance(x, str) for x in val):
            return [x.strip() for x in val if x.strip()]
    except Exception:
        match = re.search(r"\[.*\]", cleaned, flags=re.DOTALL)
        if match:
            try:
                val = json.loads(match.group(0))
                if isinstance(val, list):
                    return [str(x).strip() for x in val if str(x).strip()]
            except Exception:
                return None
    return None


def _parse_bullet_lines(raw: str) -> List[str]:
    """Fallback bullet extractor when an LLM returns numbered/bulleted text instead of JSON."""
    lines = []
    for line in raw.splitlines():
        s = re.sub(r"^\s*(?:[-*•]|\d+[.)])\s*", "", line).strip()
        if len(s) > 20:
            lines.append(s)
    return lines


def _parse_recommendations_json(raw: str) -> Optional[List[Dict[str, str]]]:
    """Safely parse structured recommendation dictionaries."""
    cleaned = _strip_code_fences(raw)
    match = re.search(r"\[.*\]", cleaned, flags=re.DOTALL)
    candidate = match.group(0) if match else cleaned
    try:
        data = json.loads(candidate)
    except Exception:
        return None
    if not isinstance(data, list):
        return None

    normalized: List[Dict[str, str]] = []
    for idx, item in enumerate(data, start=1):
        if isinstance(item, dict):
            normalized.append(
                {
                    "title": str(item.get("title", f"Recommendation {idx}")).strip(),
                    "objective": str(item.get("objective", "")).strip(),
                    "action": str(item.get("action", "")).strip(),
                    "expected_benefit": str(item.get("expected_benefit", "")).strip(),
                }
            )
    return normalized if normalized else None
