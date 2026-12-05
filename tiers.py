#!/usr/bin/env python3
"""
Tier implementations for the 3-tier cascade.
"""

import json
import logging
import re
import time
from dataclasses import dataclass
from typing import Optional

import requests

from config import (
    FIREWORKS_MODEL,
    FIREWORKS_API_BASE,
    FIREWORKS_API_KEY,
    AVAILABLE_MODELS,
    IMAGE_MODELS,
    COMPLEX_INTENTS,
    get_sorted_models_by_intent,
    FIREWORKS_MAX_TOKENS_SIMPLE,
    FIREWORKS_MAX_TOKENS_COMPLEX,
    FIREWORKS_TASK_TOKEN_CAPS,
    FIREWORKS_TEMPERATURE,
    FIREWORKS_TIMEOUT_SEC,
    FIREWORKS_MAX_RETRIES,
    FIREWORKS_RETRY_BACKOFF_BASE,
    TIER2_MAX_TOTAL_ATTEMPTS,
    HEDGE_PHRASES,
    REFUSAL_PHRASES,
    MIN_ANSWER_LENGTH,
)
from safe_math import extract_and_evaluate

logger = logging.getLogger("thrift.tiers")


@dataclass
class TierResult:
    answer: str
    confidence: float
    tier: int
    tokens_used: int
    raw_response: str = ""
    error: Optional[str] = None


# ══════════════════════════════════════════════════════════════════════
# Tier 0 — Rule-Based Heuristic
# ══════════════════════════════════════════════════════════════════════

class TierZero:
    def __init__(self):
        self.handled_count = 0
        self.attempted_count = 0

    def try_handle(self, query: str) -> Optional[TierResult]:
        self.attempted_count += 1
        query_clean = (query or "").strip()
        if not query_clean:
            return None

        result = extract_and_evaluate(query_clean)
        if result is not None:
            self.handled_count += 1
            answer = str(int(result)) if float(result).is_integer() else f"{result:.6g}"
            return TierResult(answer=answer, confidence=0.95, tier=0, tokens_used=0)

        return None

    def get_stats(self) -> dict:
        return {
            "attempted": self.attempted_count,
            "handled": self.handled_count,
            "hit_rate": round(self.handled_count / max(self.attempted_count, 1), 3),
        }


# ══════════════════════════════════════════════════════════════════════
# Tier 1 — Local Model (DISABLED)
# ═════════════════════════════════════════════════════════════════════

class TierOne:
    def __init__(self, model_name: str = None):
        self.model_name = model_name
        self._load_error = "Tier 1 disabled for submission"

    def _ensure_loaded(self):
        raise RuntimeError(self._load_error)

    def try_handle(self, query: str, context: str = "") -> TierResult:
        return TierResult(answer="", confidence=0.0, tier=1, tokens_used=0, error=self._load_error)


# ══════════════════════════════════════════════════════════════════════
# Confidence estimation
# ═════════════════════════════════════════════════════════════════════

SENTIMENT_LABELS = ("positive", "negative", "neutral", "mixed")


def _heuristic_confidence(answer: str, task_type: str = "general") -> float:
    """
    Estimate answer quality. Intent-aware checks matter: a one-word sentiment
    answer is *correct*, while a one-word factual answer usually is not.
    """
    if not answer or not answer.strip():
        return 0.0
    lower = answer.lower()

    for phrase in REFUSAL_PHRASES:
        if phrase in lower:
            return 0.05

    if task_type == "sentiment":
        cleaned = answer.strip().rstrip(".,!?;:\"'` ")
        return 0.95 if cleaned.lower() in SENTIMENT_LABELS else 0.55

    if task_type == "ner":
        try:
            parsed = json.loads(answer)
        except (ValueError, TypeError):
            return 0.5
        return 0.95 if isinstance(parsed, list) else 0.6

    if task_type == "code":
        score = 0.95 if (
            "```" in answer or re.search(r'\b(def|function|class)\b', lower)
        ) else 0.55
    elif task_type == "math":
        score = 0.95 if re.search(r'\d', answer) else 0.5
    elif task_type == "summary":
        score = 0.9 if len(answer.split()) <= 60 else 0.7
    else:
        score = 1.0
        hedge_hits = sum(1 for phrase in HEDGE_PHRASES if phrase in lower)
        if hedge_hits:
            score -= min(0.5, 0.2 * hedge_hits)
        word_count = len(answer.split())
        if word_count < 5:
            score -= 0.25
        elif word_count < 10:
            score -= 0.1
        if answer.count("?") > 2:
            score -= 0.15
        if re.search(r'\b\d+\b', answer):
            score += 0.05
        if word_count > 60:
            score += 0.05

    return round(max(0.0, min(1.0, score)), 3)


# ══════════════════════════════════════════════════════════════════════
# Tier 2 — Fireworks Remote API
# ══════════════════════════════════════════════════════════════════════

FINAL_ANSWER_MARKER = "FINAL ANSWER:"
_FINAL_ANSWER_RE = re.compile(r'final answer\s*[:\-]\s*', re.IGNORECASE)


def _extract_final_answer(raw: str) -> Optional[str]:
    if not raw:
        return None
    matches = list(_FINAL_ANSWER_RE.finditer(raw))
    if not matches:
        return None
    tail = raw[matches[-1].end():].strip()
    return tail or None


def detect_task_type(query: str, intent: str = "unknown") -> str:
    """Classify the output format a query expects (prompt / cap / confidence)."""
    lower = (query or "").lower()
    if any(k in lower for k in ("extract", "named entit", "entities", "label each")):
        return "ner"
    if "sentiment" in lower and any(
        k in lower for k in ("classify", "what is the sentiment", "sentiment of")
    ):
        return "sentiment"
    if any(k in lower for k in (
        "write a function", "write a python", "implement", "debug",
        "fix this", "fix it", "fix the", "find the error", "write code",
        "has a bug", "bug:", "def ",
    )):
        return "code"
    if any(k in lower for k in (
        "calculate", "how many", "what is the total", "percent",
        "arithmetic", "word problem",
    )):
        return "math"
    if any(k in lower for k in ("summarize", "summarise", "summary", "one sentence")):
        return "summary"
    if intent in COMPLEX_INTENTS:
        return "reasoning"
    return "general"


class TierTwo:
    def __init__(self, api_key: str = FIREWORKS_API_KEY, model: str = FIREWORKS_MODEL):
        self.api_key = api_key
        self.default_model = model
        self.call_count = 0
        self.total_tokens_used = 0
        self.failure_count = 0
        self.available_models = [m for m in AVAILABLE_MODELS if m not in IMAGE_MODELS]

    def _build_specialized_prompt(self, query: str, intent: str = "unknown", task_type: str = None):
        task_type = task_type or detect_task_type(query, intent)
        system = "You are a helpful assistant. Provide clear, accurate, and concise answers."
        hints = {
            "ner": " Return ONLY a valid JSON array of objects with 'entity' and 'type' fields. No preamble.",
            "sentiment": " Reply with exactly one word: Positive, Negative, Neutral, or Mixed.",
            "code": " Provide ONLY the code in a ```python code block. No explanation.",
            "math": " State the final numerical answer first, then show work only if needed.",
            "summary": " Provide a one-sentence summary.",
            "reasoning": " Work step by step, then state the answer clearly at the end.",
        }
        system += hints.get(task_type, "")
        return system, query

    def _post_process_answer(self, raw_answer: str, query: str, task_type: str = None) -> str:
        answer = (raw_answer or "").strip()
        task_type = task_type or detect_task_type(query)

        if task_type == "ner":
            start, end = answer.find("["), answer.rfind("]")
            if start != -1 and end > start:
                candidate = answer[start:end + 1]
                try:
                    if isinstance(json.loads(candidate), list):
                        return candidate
                except (ValueError, TypeError):
                    pass
            return answer

        if task_type == "sentiment":
            label_words = re.findall(r"[A-Za-z]+", answer.lower())
            if len(label_words) == 1 and label_words[0] in SENTIMENT_LABELS:
                return label_words[0].capitalize()
            lower_ans = answer.lower()
            for label in SENTIMENT_LABELS:
                for m in re.finditer(r'\b' + label + r'\b', lower_ans):
                    prefix = lower_ans[max(0, m.start() - 16):m.start()]
                    if re.search(r"\b(not|isn't|wasn't|non)\s+$", prefix):
                        continue
                    return label.capitalize()
            return answer

        if task_type == "math":
            # Prefer an explicit final-answer marker, then the last number seen.
            focus = _extract_final_answer(raw_answer) or answer
            m = re.search(
                r'(?:final\s+answer|answer|result)\s*(?:is|:|=)\s*\$?\s*(-?\d[\d,]*(?:\.\d+)?)',
                focus, re.IGNORECASE,
            )
            if m:
                return m.group(1).replace(",", "")
            matches = re.findall(r'-?\d[\d,]*(?:\.\d+)?', focus)
            if matches:
                return matches[-1].replace(",", "")
            return answer

        if task_type == "code":
            if "```" in answer:
                start = answer.find("```")
                end = answer.find("```", start + 3)
                if end != -1:
                    return answer[start:end + 3]

        return answer

    def try_handle(
        self,
        query: str,
        context: str = "",
        intent: str = "unknown",
        time_budget_remaining: float = None,
    ) -> TierResult:
        if not self.api_key:
            return TierResult(answer="", confidence=0.0, tier=2, tokens_used=0, error="FW_API_KEY not set")

        models_to_try = get_sorted_models_by_intent(intent, self.available_models)
        if not models_to_try:
            return TierResult(answer="", confidence=0.0, tier=2, tokens_used=0, error="No available models")

        task_type = detect_task_type(query, intent)
        system_prompt, user_content = self._build_specialized_prompt(query, intent, task_type)
        if context:
            user_content = f"Context: {context}\n\n{user_content}"

        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_content},
        ]
        max_tokens = FIREWORKS_TASK_TOKEN_CAPS.get(
            task_type,
            FIREWORKS_MAX_TOKENS_COMPLEX if intent in COMPLEX_INTENTS else FIREWORKS_MAX_TOKENS_SIMPLE,
        )

        timeout = FIREWORKS_TIMEOUT_SEC
        if time_budget_remaining is not None:
            if time_budget_remaining <= 2:
                return TierResult(answer="", confidence=0.0, tier=2, tokens_used=0,
                                  error="Time budget exhausted")
            timeout = min(timeout, max(2, int(time_budget_remaining - 1)))

        last_error = None
        total_attempts = 0

        for model_to_try in models_to_try:
            if total_attempts >= TIER2_MAX_TOTAL_ATTEMPTS:
                break
            for attempt in range(1, FIREWORKS_MAX_RETRIES + 1):
                if total_attempts >= TIER2_MAX_TOTAL_ATTEMPTS:
                    break
                total_attempts += 1
                self.call_count += 1
                try:
                    response = requests.post(
                        f"{FIREWORKS_API_BASE}/chat/completions",
                        headers={"Authorization": f"Bearer {self.api_key}", "Content-Type": "application/json"},
                        json={"model": model_to_try, "messages": messages, "max_tokens": max_tokens, "temperature": FIREWORKS_TEMPERATURE},
                        timeout=timeout,
                    )

                    if response.status_code == 200:
                        data = response.json()
                        choice = data["choices"][0]["message"]
                        raw_answer = (choice.get("content") or "").strip()
                        tokens_used = int(data.get("usage", {}).get("total_tokens", 0) or 0)
                        self.total_tokens_used += tokens_used
                        answer = self._post_process_answer(raw_answer, query, task_type)
                        confidence = _heuristic_confidence(answer, task_type)
                        return TierResult(answer=answer, confidence=confidence, tier=2,
                                          tokens_used=tokens_used, raw_response=str(data))

                    if response.status_code == 429:
                        last_error = "Rate limited (429)"
                        self._backoff(attempt, time_budget_remaining)
                        continue
                    if response.status_code >= 500:
                        last_error = f"Server error ({response.status_code})"
                        self._backoff(attempt, time_budget_remaining)
                        continue

                    last_error = f"API error {response.status_code}: {response.text[:100]}"
                    break

                except requests.exceptions.Timeout:
                    last_error = f"Timeout after {timeout}s"
                    self._backoff(attempt, time_budget_remaining)
                except Exception as e:
                    last_error = f"Unexpected error: {e}"
                    self._backoff(attempt, time_budget_remaining)

        self.failure_count += 1
        logger.error(f"[Tier 2] Exhausted {total_attempts} attempts: {last_error}")
        return TierResult(answer="", confidence=0.0, tier=2, tokens_used=0, error=last_error)

    def _backoff(self, attempt: int, time_budget_remaining: float = None):
        delay = FIREWORKS_RETRY_BACKOFF_BASE ** attempt
        if time_budget_remaining is not None:
            delay = min(delay, max(0.0, time_budget_remaining - 2))
        if delay <= 0:
            return
        logger.warning(f"[Tier 2] Retrying in {delay:.1f}s (attempt {attempt})")
        time.sleep(delay)

    def get_stats(self) -> dict:
        return {"calls": self.call_count, "failures": self.failure_count, "total_tokens_used": self.total_tokens_used}