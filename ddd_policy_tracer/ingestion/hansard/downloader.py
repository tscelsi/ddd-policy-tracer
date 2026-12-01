"""Module for downloading Hansard xml documents."""

import logging
import time
from pathlib import Path

from bs4 import BeautifulSoup
from paths import DATA_DIR
from selenium.webdriver.common.by import By
from selenium.webdriver.firefox.webdriver import WebDriver
from selenium.webdriver.support import expected_conditions as EC  # noqa
from selenium.webdriver.support.ui import WebDriverWait

from ddd_policy_tracer.ingestion.hansard.browser import create_driver
from ddd_policy_tracer.ingestion.hansard.models import HouseType

logger = logging.getLogger(__name__)
HANSARD_DIR: Path = Path(DATA_DIR) / "hansard"


class HansardDownloader:
    """Download hansard xml.

    Taken loosely from:

    Sherratt, Tim. (2019, November 17).
    GLAM-Workbench/australian-commonwealth-hansard (Version v0.1.0).
    Zenodo. http://doi.org/10.5281/zenodo.3544706
    """

    def __init__(self, driver: WebDriver) -> None:
        """Bind the browser session used to fetch proceedings XML."""
        self.driver = driver

    def download_hansard_xml(
        self,
        house: HouseType,
        url: str,
        overwrite: bool = False,
    ) -> Path:
        """Save the proceedings XML using the configured browser session."""
        logger.debug(f"[{house.value}, {url}] downloading")
        self.driver.get(url)
        elem = WebDriverWait(self.driver, 15).until(
            EC.element_to_be_clickable(
                (By.XPATH, "//a[.//span[contains(text(), 'View XML')]]"),
            ),
        )
        try:
            elem.click()
        except Exception as e:
            logger.error(f"[{house.value}, {url}] error clicking link: {e}")
            raise ValueError("Could not click View XML link") from e
        # switch to new tab
        WebDriverWait(self.driver, 10).until(EC.number_of_windows_to_be(2))
        self.driver.switch_to.window(self.driver.window_handles[-1])
        WebDriverWait(self.driver, 10).until(
            EC.presence_of_element_located((By.TAG_NAME, "hansard")),
        )
        time.sleep(2)
        xml_content = self.driver.page_source
        logger.debug(f"[{house.value}, {url}] downloaded")
        soup = BeautifulSoup(xml_content, "xml")
        date = soup.find("session.header").find("date").text  # type: ignore
        # check if file already exists
        filepath = HANSARD_DIR / house.value / f"hansard-{date}.xml"
        if not filepath.exists() or overwrite:
            with open(filepath, "w", encoding="utf-8") as f:
                f.write(xml_content)
            logger.debug(f"[{house.value}, {url}] saved hansard-{date}.xml")
        else:
            logger.debug(
                f"[{house.value}, {url}] hansard-{date}.xml already exists, skipping save"  # noqa
            )
        self.driver.close()
        self.driver.switch_to.window(self.driver.window_handles[0])
        return filepath


def download_one(url: str, overwrite: bool = False) -> None:
    """Download hansard proceedings from a specific url."""
    driver = create_driver(headless=True)
    downloader = HansardDownloader(driver)
    downloader.download_hansard_xml(HouseType.HOR, url, overwrite=overwrite)
    driver.quit()


if __name__ == "__main__":
    download_one(
        "https://www.aph.gov.au/Parliamentary_Business/Hansard/Hansard_Display?bid=chamber/hansardr/29171/&sid=0000",
        overwrite=False,
    )
