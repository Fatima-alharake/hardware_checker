from __future__ import annotations

from collections.abc import Callable
from typing import Any

import pytest

from src.extractor import (
    ExtractedRequirement,
    ExtractionResult,
    RelationAnalysisResult,
    RequirementRelation,
)


class FakeStructuredLLM:
    def __init__(self, schema: type, responses: dict[type, list[Any]]) -> None:
        self._schema = schema
        self._responses = responses

    def invoke(self, prompt: str) -> Any:
        queue = self._responses.get(self._schema, [])
        if not queue:
            return self._schema()
        return queue.pop(0)


class FakeLLM:
    def __init__(self, responses: dict[type, list[Any]]) -> None:
        self._responses = {k: list(v) for k, v in responses.items()}

    def with_structured_output(self, schema: type) -> FakeStructuredLLM:
        return FakeStructuredLLM(schema, self._responses)


@pytest.fixture
def make_fake_llm() -> Callable[..., FakeLLM]:
    def _factory(
        *,
        requirements: list[ExtractedRequirement] | None = None,
        relations: list[RequirementRelation] | None = None,
    ) -> FakeLLM:
        return FakeLLM(
            {
                ExtractionResult: [ExtractionResult(requirements=requirements or [])],
                RelationAnalysisResult: [RelationAnalysisResult(relations=relations or [])],
            }
        )

    return _factory


@pytest.fixture
def bom_conflict_llm(make_fake_llm: Callable[..., FakeLLM]) -> FakeLLM:
    return make_fake_llm(
        requirements=[
            ExtractedRequirement(
                id="REQ-02",
                statement="Integrate 5G modem adding 65 EUR to 150 EUR base BOM",
                metric="215 EUR",
                subsystem="RF",
                stakeholder="Sarah",
                stakeholder_role="Client PM",
            )
        ],
        relations=[
            RequirementRelation(
                new_req_id="REQ-02",
                existing_req_id="REQ-01",
                relation="CONFLICTS_WITH",
                reason="215 EUR BOM exceeds 180 EUR budget.",
            )
        ],
    )
