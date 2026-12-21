"""The changelog, which the Release workflow reads: Unreleased, then each version, newest
first, with its date, its notes and a link to its changes."""

import re
from datetime import date
from pathlib import Path

APP = Path(__file__).resolve().parent.parent
REPOSITORY = "https://github.com/Yuvraj2710/IncompressibleCFD-app"
TEXT = (APP / "CHANGELOG.md").read_text()
#: The headings of its sections, (name, date): Unreleased, then each version.
HEADINGS = re.findall(r"^## \[(.+?)\](?: - (\S+))?$", TEXT, re.M)


def number(version: str) -> tuple[int, ...]:
    return tuple(int(part) for part in version.split("."))


def test_unreleased_comes_first_then_each_version_newest_first():
    assert HEADINGS[0] == ("Unreleased", "")
    versions = HEADINGS[1:]
    assert versions
    for version, day in versions:
        assert re.fullmatch(r"\d+\.\d+\.\d+", version)
        date.fromisoformat(day)
    numbers = [number(version) for version, _ in versions]
    assert numbers == sorted(set(numbers), reverse=True)
    days = [day for _, day in versions]
    assert days == sorted(days, reverse=True)


def test_each_version_has_notes_for_its_release():
    sections = re.split(r"^## .*$", TEXT.split("\n[Unreleased]: ")[0], flags=re.M)
    assert len(sections) == len(HEADINGS) + 1          # the introduction, then each section
    assert all(section.strip() for section in sections[2:])


def test_each_heading_links_to_its_changes():
    links = dict(re.findall(r"^\[(.+?)\]: (\S+)$", TEXT, re.M))
    names = [name for name, _ in HEADINGS]
    assert list(links) == names
    tags = [f"v{name}" for name in names[1:]]
    assert links["Unreleased"] == f"{REPOSITORY}/compare/{tags[0]}...HEAD"
    for version, newer, older in zip(names[1:], tags, tags[1:]):
        assert links[version] == f"{REPOSITORY}/compare/{older}...{newer}"
    assert links[names[-1]] == f"{REPOSITORY}/releases/tag/{tags[-1]}"
