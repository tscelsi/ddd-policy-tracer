import pytest

from ddd_policy_tracer.ingestion.hansard.division import parse_name


@pytest.mark.parametrize(
    "name, expected",
    [
        ("Smith, J. A.", ["smith", "j", "a"]),
        ("O'Connor, M.", ["o'connor", "m"]),
        ("Johnson-Smith, L. K.", ["johnson-smith", "l", "k"]),
        ("van Niemens, S.", ["van niemens", "s"]),
        ("Davis, T. R. (Teller)", ["davis", "t", "r"]),
        ("van Niemens, M. J. (Teller)", ["van niemens", "m", "j"]),
        ("Lee, C.", ["lee", "c"]),
        ("O'Neill, D. M", ["o'neill", "d", "m"]),
        ("O'Neill, D M", ["o'neill", "d", "m"]),
        ("Bell, S..", ["bell", "s"]),
    ],
)
def test_parse_name(name: str, expected: list[str]):
    assert parse_name(name) == expected
