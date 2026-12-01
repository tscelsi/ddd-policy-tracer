"""Shared Firefox setup for Hansard source acquisition."""

from selenium import webdriver
from selenium.webdriver.firefox.options import Options
from selenium.webdriver.firefox.webdriver import WebDriver

HANSARD_USER_AGENT = (
    "Mozilla/5.0 (Macintosh; Intel Mac OS X 10.15; rv:143.0) "
    "Gecko/20100101 Firefox/143.0"
)


def create_driver(headless: bool = False) -> WebDriver:
    """Create a Firefox session configured for official Hansard pages."""
    options = Options()
    options.set_preference("general.useragent.override", HANSARD_USER_AGENT)
    if headless:
        options.add_argument("--headless")
    return webdriver.Firefox(options=options)
