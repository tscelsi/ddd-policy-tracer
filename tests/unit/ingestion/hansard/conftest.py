"""Fixtures and setup for hansard tests."""

import pytest
from bs4 import BeautifulSoup

from ddd_policy_tracer.ingestion.hansard.models import HouseType, Talker
from ddd_policy_tracer.ingestion.hansard.parser import Parser
from ddd_policy_tracer.ingestion.hansard.talker_repository import (
    InMemoryTalkerRepository,
)
from ddd_policy_tracer.paths import TEST_DIR

HANSARD_DIR = TEST_DIR / "unit" / "ingestion" / "hansard"
HANSARD_FILE_DIR = HANSARD_DIR / "_files"


@pytest.fixture
def sample_soup() -> BeautifulSoup:
    """Soup fixture."""
    with open(
        HANSARD_FILE_DIR / "test_hansard.xml",
        encoding="utf-8",
    ) as f:
        xml_content = f.read()
    return BeautifulSoup(xml_content, "xml")


@pytest.fixture
def parser() -> Parser:
    """Parser fixture."""
    p = Parser(
        HouseType.HOR,
        HANSARD_FILE_DIR / "test_hansard.xml",
        InMemoryTalkerRepository(),
    )
    p.debate_category = "BILLS"
    p.subdebate_1_title = "Repeal Net Zero Bill 2025"
    return p


@pytest.fixture
def talker() -> Talker:
    """Talker fixture."""
    return Talker(
        id="83M",
        name="Smith, John",
        first_name="John",
        last_name="Smith",
        electorate="Sydney",
        party="ALP",
    )
