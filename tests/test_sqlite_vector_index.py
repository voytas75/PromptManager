"""Verify that a real local index uses the existing catalog embeddings."""

from pathlib import Path
from uuid import uuid4

from core.prompt_manager import PromptManager
from core.repository import PromptRepository
from core.vector_index import INDEX_FILE
from models.prompt_model import Prompt


def test_existing_catalog_vectors_are_indexed_once_without_a_provider(tmp_path: Path) -> None:
    db = tmp_path / "catalog.sqlite3"
    index = tmp_path / "index"
    index.mkdir()
    old_index = index / "chroma.sqlite3"
    old_index.write_bytes(b"old index placeholder")
    repo = PromptRepository(str(db))
    matching = Prompt(
        id=uuid4(),
        name="Matching",
        description="Match",
        context="Body",
        category="Test",
        ext4=[1.0, 0.0],
    )
    different = Prompt(
        id=uuid4(),
        name="Different",
        description="Other",
        context="Other body",
        category="Other",
        ext4=[0.0, 1.0],
    )
    repo.add(matching)
    repo.add(different)

    def startup() -> PromptManager:
        return PromptManager(chroma_path=str(index), db_path=str(db), enable_background_sync=False)

    manager = startup()
    assert (index / INDEX_FILE).is_file()
    assert old_index.read_bytes() == b"old index placeholder"
    assert [prompt.id for prompt in manager.search_prompts("", 1, embedding=[1.0, 0.0])] == [
        matching.id
    ]
    assert manager.collection.count() == 2
    manager.reset_vector_store()
    assert startup().collection.count() == 0
