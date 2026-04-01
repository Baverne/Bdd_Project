from dataclasses import dataclass
from typing import Tuple


@dataclass
class Chunk:
    doc_id: str
    text: str


SearchResult = Tuple[str, float, str]
