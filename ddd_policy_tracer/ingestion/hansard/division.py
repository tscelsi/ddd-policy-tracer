"""Module for parsing a division from the hansard XML structure.

The general layout of a division is as follows:

<division>
    <division.header>
        <body>
            <p class="HPS-DivisionPreamble">The House divided. [09:11]<br/>
                (The Speaker—Hon. Milton Dick)
            </p>
        </body>
    </division.header>
    <division.data>
        <ayes>
            <num.votes>3</num.votes>
            <title>AYES</title>
            <names>
                <name>Lastname, A. B.</name>
                <name>Lastname, A. B.</name>
                <name>Lastname, A. B.</name>
            </names>
        </ayes>
        <noes>
            <num.votes>2</num.votes>
            <title>NOES</title>
            <names>
                <name>Lastname, A. B.</name>
                <name>Lastname, A. B.</name>
            </names>
        </noes>
        <pairs>
            <num.votes>0</num.votes>
            <title>PAIRS</title>
            <names/>
        </pairs>
    </division.data>
    <division.result>
        <body>
            <p class="HPS-DivisionFooter">Question agreed to. </p>
        </body>
    </division.result>
</division>
"""

import re

PATTERN = re.compile(
    r"^([A-Za-z][A-Za-z'-]*(?:\s+[A-Za-z][A-Za-z'-]*)*),\s+(([A-Za-z]\.*\s*)+)\s*(?:\(Teller\))?$"  # noqa
)


def parse_name(name: str) -> list[str]:
    """Parse a division name into a list of parts.

     e.g. 'Smith J. L.' -> ['smith', 'j', 'l']

    Args:
        name (str): The name to parse.

    Returns:
        list[str]: The list of name parts.
    """
    match = PATTERN.match(name.strip())
    if not match:
        return []
    last_name = match.group(1).casefold()
    initials = re.findall(r"[A-Za-z]", match.group(2).casefold())
    return [last_name, *initials]
