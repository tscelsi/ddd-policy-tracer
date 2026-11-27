import pytest
from bs4 import BeautifulSoup

from ddd_policy_tracer.ingestion.hansard.models import DivisionPart, HouseType, Part, SpeechPart
from ddd_policy_tracer.ingestion.hansard.parser import Parser, extract_name
from ddd_policy_tracer.ingestion.hansard.talker_repository import InMemoryTalkerRepository

from .conftest import HANSARD_FILE_DIR


def test_parse_speech_content(parser: Parser):
    speech_tag = parser.soup.find("speech")
    speech_parts = parser.parse_speech(0, speech_tag)
    assert len(speech_parts) > 0
    assert speech_parts[0].speech_content.endswith(
        "as a parliament, we honour them.",
    )


def test_parse_speech_content_with_interjection(parser: Parser):
    speech_tag = parser.soup.find_all("debate")[2].find_all("speech")[1]
    assert speech_tag is not None
    assert speech_tag.find("a", {"type": "MemberInterjecting"}) is not None
    speech_parts = parser.parse_speech(0, speech_tag)
    assert len(speech_parts) > 0
    assert speech_parts[0].speech_content.endswith(
        "hey have been assessed as needing.",
    )


def test_parse_speech_content_with_interjection_and_continuation(
    parser: Parser,
):
    speech_tag = parser.soup.find_all("debate")[2].find_all("speech")[2]
    assert speech_tag is not None
    assert speech_tag.find("a", {"type": "MemberInterjecting"}) is not None
    speech_parts = parser.parse_speech(0, speech_tag)
    assert len(speech_parts) == 3
    assert speech_parts[0].speech_content.endswith("They had to suffer—")
    assert speech_parts[0].part_seq == 0
    assert speech_parts[2].speech_content.startswith(
        "yes—to bring forward 20,000",
    )
    assert speech_parts[2].speech_content.endswith(
        "older people in this country.",
    )


def test_parse_speech_content_no_interjection(parser: Parser):
    speech_tag = parser.soup.find("speech")
    assert speech_tag is not None
    assert speech_tag.find("a", {"type": "MemberInterjecting"}) is None
    speech = parser.parse_speech(0, speech_tag)
    assert len(speech) == 1
    assert speech[0].speech_content.endswith(
        "as a parliament, we honour them.",
    )


def test_parse_speech_content_single_interjection(parser: Parser):
    speech_tag = parser.soup.find_all("debate")[2].find_all("speech")[1]
    assert speech_tag is not None
    assert speech_tag.find("a", {"type": "MemberInterjecting"}) is not None
    speech = parser.parse_speech(0, speech_tag)
    assert len(speech) == 2
    assert speech[0].type.name == "SPEECH"
    assert speech[0].speech_part_type.name == "SPEECH"
    assert speech[1].speech_part_type.name == "INTERJECTION"
    assert speech[1].speech_content.endswith(
        "required to speak to the amendments.",
    )


def test_parse_speech_content_single_interjection_and_continuation(
    parser: Parser,
):
    speech_tag = parser.soup.find_all("debate")[2].find_all("speech")[2]
    assert speech_tag is not None
    assert speech_tag.find("a", {"type": "MemberInterjecting"}) is not None
    speech = parser.parse_speech(0, speech_tag)
    assert len(speech) == 3
    assert speech[0].speech_part_type.name == "SPEECH"
    assert speech[1].speech_part_type.name == "INTERJECTION"
    assert speech[2].speech_part_type.name == "CONTINUATION"


async def test_parse_bill_id():
    parser = Parser(
        HouseType.HOR,
        HANSARD_FILE_DIR / "test_two_consecutive_bills.xml",
        InMemoryTalkerRepository(),
    )
    speech_parts = await parser.parse_chamber(
        parser.soup.find("chamber.xscript"),
    )
    assert len(speech_parts) == 6
    assert speech_parts[0].bill_ids == ["r7346"]
    assert speech_parts[3].bill_ids == ["r7347"]


@pytest.mark.parametrize(
    "line,house,expected_first_name,expected_last_name",
    [
        (
            "Brockman, Sen Slade (The DEPUTY PRESIDENT)",
            HouseType.SENATE,
            "Slade",
            "Brockman",
        ),
        ("Senator Henderson interjecting—", HouseType.SENATE, "", ""),
        (
            "Sterle, Sen Glenn (The ACTING DEPUTY PRESIDENT)",
            HouseType.SENATE,
            "Glenn",
            "Sterle",
        ),
        ("Hodgins-May, Sen Steph", HouseType.SENATE, "Steph", "Hodgins-May"),
        ("Lines, Sen Sue (The PRESIDENT)", HouseType.SENATE, "Sue", "Lines"),
        (
            "Hodgins-May, Sen Steph-gr",
            HouseType.SENATE,
            "Steph-gr",
            "Hodgins-May",
        ),
        (
            "Hodgins-May, Sen Steph Ann (The ACTING DEPUTY PRESIDENT)",
            HouseType.SENATE,
            "Steph Ann",
            "Hodgins-May",
        ),
        (
            "Sharkie, Rebekha MP (The DEPUTY SPEAKER)",
            HouseType.HOR,
            "Rebekha",
            "Sharkie",
        ),
        ("Dick, Milton MP (The SPEAKER)", HouseType.HOR, "Milton", "Dick"),
    ],
)
def test_extract_name(
    line: str,
    house: HouseType,
    expected_first_name: str,
    expected_last_name: str,
):
    assert extract_name(line, house) == (
        expected_first_name,
        expected_last_name,
    )


async def test_parse_subdebate_simple(parser: Parser):
    subdebate = BeautifulSoup(
        """<subdebate.1>
        <subdebateinfo>
          <title>National Environmental Protection Agency Bill 2025</title>
          <page.no>53</page.no>
        </subdebateinfo>
        <subdebate.text>
          <body>
            <a href="r7393" type="Bill">
              <p class="HPS-SubDebate">
                <span class="HPS-SubDebate">something here</span>
              </p>
            </a>
          </body>
        </subdebate.text>
        <speech>
          <talk.start>
            <talker>
              <page.no>65</page.no>
              <time.stamp/>
              <name role="metadata">Albanese, Anthony MP</name>
              <name.id>R36</name.id>
              <electorate>Grayndler</electorate>
              <party>ALP</party>
              <in.gov/>
              <first.speech/>
            </talker>
          </talk.start>
          <talk.text>
            <body>
              <p class="HPS-Normal">
                <span class="HPS-Normal">Speech Text</span>
              </p>
            </body>
          </talk.text>
        </speech>
        </subdebate.1>""",
        "xml",
    )
    await parser.parse_subdebate(subdebate.find("subdebate.1"), 0, type="1")
    assert parser.bill_ids == ["r7393"]
    assert len(parser.parts) == 1
    part = parser.parts[0]
    assert part.subdebate_1_title == "National Environmental Protection Agency Bill 2025"
    assert part.subdebate_1_info is None
    assert part.subdebate_2_seq is None


async def test_parse_subdebate_2_simple(parser: Parser):
    subdebate = BeautifulSoup(
        """<subdebate.2>
          <subdebateinfo>
            <title>Consideration in Detail</title>
            <page.no>57</page.no>
          </subdebateinfo>
          <subdebate.text>
            <body background="" style="" xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main" xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main" xmlns:o="urn:schemas-microsoft-com:office:office" xmlns:v="urn:schemas-microsoft-com:vml" xmlns:wx="http://schemas.microsoft.com/office/word/2003/auxHint" xmlns:aml="http://schemas.microsoft.com/aml/2001/core" xmlns:pic="http://schemas.openxmlformats.org/drawingml/2006/picture" xmlns:w10="urn:schemas-microsoft-com:office:word" xmlns:wp="http://schemas.openxmlformats.org/drawingml/2006/wordprocessingDrawing" xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships">
              <p class="HPS-SubSubDebate" style="direction:ltr;unicode-bidi:normal;">
                <span class="HPS-SubSubDebate">Consideration in Detail</span>
              </p>
              <p class="HPS-Normal" style="direction:ltr;unicode-bidi:normal;">
                <span class="HPS-Normal">Bill—by leave—taken as a whole.</span>
              </p>
            </body>
          </subdebate.text>
          <speech>
          <talk.start>
            <talker>
              <page.no>65</page.no>
              <time.stamp/>
              <name role="metadata">Albanese, Anthony MP</name>
              <name.id>R36</name.id>
              <electorate>Grayndler</electorate>
              <party>ALP</party>
              <in.gov/>
              <first.speech/>
            </talker>
          </talk.start>
          <talk.text>
            <body>
              <p class="HPS-Normal">
                <span class="HPS-Normal">Speech Text</span>
              </p>
            </body>
          </talk.text>
        </speech>
          </subdebate.2>""",
        "xml",
    )
    await parser.parse_subdebate(subdebate.find("subdebate.2"), 0, type="2")
    assert len(parser.parts) == 1
    part = parser.parts[0]
    assert part.subdebate_2_title == "Consideration in Detail"
    assert part.subdebate_2_info == "Bill—by leave—taken as a whole."


async def test_parse_subdebate_1_speech(parser: Parser):
    subdebate = BeautifulSoup(
        """<subdebate.1>
        <subdebateinfo>
          <title>Milano Cortina Olympic and Paralympic Winter Games</title>
          <page.no>65</page.no>
        </subdebateinfo>
        <subdebate.text>
          <body>
            <p class="HPS-SubDebate">
              <span class="HPS-SubDebate">Milano</span>
            </p>
          </body>
        </subdebate.text>
        <speech>
          <talk.start>
            <talker>
              <page.no>65</page.no>
              <time.stamp/>
              <name role="metadata">Albanese, Anthony MP</name>
              <name.id>R36</name.id>
              <electorate>Grayndler</electorate>
              <party>ALP</party>
              <in.gov/>
              <first.speech/>
            </talker>
          </talk.start>
          <talk.text>
            <body>
              <p class="HPS-Normal">
                <span class="HPS-Normal">Speech Text</span>
              </p>
            </body>
          </talk.text>
        </speech>
      </subdebate.1>""",
        "xml",
    )
    await parser.parse_subdebate(subdebate.find("subdebate.1"), 0, type="1")
    assert len(parser.parts) == 1
    part = parser.parts[0]
    assert part.subdebate_1_title == "Milano Cortina Olympic and Paralympic Winter Games"
    assert part.subdebate_1_info is None
    assert part.subdebate_2_title is None
    assert part.subdebate_2_info is None


async def test_parse_subdebate_2_speech(parser: Parser):
    subdebate = BeautifulSoup(
        """<subdebate.1>
        <subdebateinfo>
          <title>Australian Centre for Disease Control Bill 2025</title>
          <page.no>1</page.no>
        </subdebateinfo>
        <subdebate.text>
          <body background="" style="" xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main" xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main" xmlns:o="urn:schemas-microsoft-com:office:office" xmlns:v="urn:schemas-microsoft-com:vml" xmlns:wx="http://schemas.microsoft.com/office/word/2003/auxHint" xmlns:aml="http://schemas.microsoft.com/aml/2001/core" xmlns:pic="http://schemas.openxmlformats.org/drawingml/2006/picture" xmlns:w10="urn:schemas-microsoft-com:office:word" xmlns:wp="http://schemas.openxmlformats.org/drawingml/2006/wordprocessingDrawing" xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships">
            <a href="r7369" type="Bill">
              <p class="HPS-SubDebate">
                <span class="HPS-SubDebate">Australian Centre for Disease Control Bill 2025</span>
              </p>
            </a>
          </body>
        </subdebate.text>
        <subdebate.2>
          <subdebateinfo>
            <title>Consideration of Senate Message</title>
            <page.no>1</page.no>
          </subdebateinfo>
          <subdebate.text>
            <body>
              <p class="HPS-Normal" style="direction:ltr;unicode-bidi:normal;">
                <span class="HPS-Normal">Bill returned from the Senate with amendments.</span>
              </p>
            </body>
          </subdebate.text>
          <speech>
            <talk.start>
              <talker>
                <page.no>2</page.no>
                <time.stamp/>
                <name role="metadata">Albanese, Anthony MP</name>
                <name.id>R36</name.id>
                <electorate>Grayndler</electorate>
                <party>ALP</party>
                <in.gov/>
                <first.speech/>
              </talker>
            </talk.start>
            <talk.text>
              <body>
                <p class="HPS-Normal">
                  test1
                </p>
              </body>
            </talk.text>
          </speech>
          <speech>
            <talk.start>
              <talker>
                <page.no>2</page.no>
                <time.stamp/>
                <name role="metadata">Albanese, Anthony MP</name>
                <name.id>R36</name.id>
                <electorate>Grayndler</electorate>
                <party>ALP</party>
                <in.gov/>
                <first.speech/>
              </talker>
            </talk.start>
            <talk.text>
              <body>
                <p class="HPS-Normal">
                  test2
                </p>
              </body>
            </talk.text>
          </speech>
        </subdebate.2>
      </subdebate.1>""",
        "xml",
    )
    await parser.parse_subdebate(subdebate.find("subdebate.1"), 0, type="1")
    assert len(parser.parts) == 2
    part1 = parser.parts[0]
    part2 = parser.parts[1]
    assert part1.subdebate_1_seq == 0
    assert part1.subdebate_2_seq == 0
    assert part1.speech_seq == 0
    assert part1.speech_content == "test1"
    assert part2.subdebate_1_seq == 0
    assert part2.subdebate_2_seq == 0
    assert part2.speech_seq == 1
    assert part2.speech_content == "test2"


def assert_part(
    part: Part,
    type: type[DivisionPart] | type[SpeechPart] | type[Part],
    debate_seq: int,
    subdebate_1_seq: int | None,
    subdebate_2_seq: int | None,
    speech_seq: int | None,
):
    assert isinstance(part, type)
    assert part.debate_seq == debate_seq
    assert part.subdebate_1_seq == subdebate_1_seq
    assert part.subdebate_2_seq == subdebate_2_seq
    assert getattr(part, "speech_seq", None) == speech_seq


async def test_parse_chamber_subdebate_sequencing():
    """Test the sequencing of debates, subdebates, and speeches across
    two debates. This just to check everything is set correctly
    so that we can recreate the structure later on.
    """
    parser = Parser(
        HouseType.HOR,
        HANSARD_FILE_DIR / "test_subdebate_sequencing.xml",
        InMemoryTalkerRepository(),
    )
    await parser.parse_chamber(parser.soup.find("hansard"))
    assert len(parser.parts) == 7  # 4 speeches + 1 division + 2 first readings
    # debate 1
    assert_part(parser.parts[0], SpeechPart, 0, 0, 0, 0)
    assert_part(parser.parts[1], DivisionPart, 0, 0, 0, 1)
    assert_part(parser.parts[2], Part, 0, 1, 0, None)  # first reading
    assert_part(parser.parts[3], SpeechPart, 0, 1, 1, 0)
    assert_part(parser.parts[4], Part, 0, 2, 0, None)  # first reading
    assert_part(parser.parts[5], SpeechPart, 0, 2, 1, 0)
    # debate 2
    assert_part(parser.parts[6], SpeechPart, 1, 0, None, 0)


async def test_parse_chamber():
    parser = Parser(
        HouseType.HOR,
        HANSARD_FILE_DIR / "test_chamber.xml",
        InMemoryTalkerRepository(),
    )
    await parser.parse_chamber(parser.soup.find("chamber.xscript"))
    assert len(parser.parts) == 4
    assert parser.parts[0].debate_seq == 0
    assert parser.parts[0].subdebate_1_seq == 0
    assert parser.parts[0].subdebate_2_seq is None
    assert parser.parts[0].bill_ids == ["r7343"]
    assert parser.parts[0].speech_content == "First speech."
    assert parser.parts[1].debate_seq == 0
    assert parser.parts[1].subdebate_1_seq == 0
    assert parser.parts[1].subdebate_2_seq is None
    assert parser.parts[1].bill_ids == ["r7343"]
    assert parser.parts[1].speech_content == "Second speech."
    assert parser.parts[2].debate_seq == 0
    assert parser.parts[2].subdebate_1_seq == 0
    assert parser.parts[2].subdebate_2_seq == 0
    assert parser.parts[2].bill_ids == ["r7343"]
    assert parser.parts[2].speech_content == "Third speech."
    assert parser.parts[3].debate_seq == 0
    assert parser.parts[3].subdebate_1_seq == 0
    assert parser.parts[3].subdebate_2_seq == 1
    assert parser.parts[3].bill_ids == ["r7343"]
    assert parser.parts[3].speech_content == "Fourth speech."


async def test_parse(parser: Parser):
    await parser.parse()


# def test_parse_division():
#     soup = BeautifulSoup(
#         """<division>
#             <division.header>
#               <body>
#                 <p class="HPS-DivisionPreamble">The House divided. [09:36]<br/>(The Speaker—Hon. Milton Dick) </p>
#               </body>
#             </division.header>
#             <division.data>
#               <ayes>
#                 <num.votes>1</num.votes>
#                 <title>AYES</title>
#                 <names>
#                   <name>Boele, N.</name>
#                 </names>
#               </ayes>
#               <noes>
#                 <num.votes>2</num.votes>
#                 <title>NOES</title>
#                 <names>
#                   <name>Abdo, B. J.</name>
#                   <name>Ambihaipahar, A.</name>
#                 </names>
#               </noes>
#               <pairs>
#                 <num.votes>0</num.votes>
#                 <title>PAIRS</title>
#                 <names/>
#               </pairs>
#             </division.data>
#             <division.result>
#               <body>
#                 <p class="HPS-DivisionFooter">Question negatived. </p>
#               </body>
#             </division.result>
#           </division>""",
#         "xml",
#     )
#     parser = Parser(HouseType.HOR, None)
#     division = parser._parse_division(soup.find("division"))
#     assert division is not None
#     assert division.ayes == ["Boele, N."]
#     assert division.noes == ["Abdo, B. J.", "Ambihaipahar, A."]
#     assert division.pairs == []
#     assert division.result == DivionsResultType.NEGATIVED
