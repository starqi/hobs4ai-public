from dataclasses import dataclass

@dataclass
class RedditEntry:
    title: str
    url: str
    response: str | None

@dataclass
class RedditFeed:
    entries: list[RedditEntry]
