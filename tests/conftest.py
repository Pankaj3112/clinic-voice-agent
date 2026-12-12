import pytest

from clinic_agent.service import ClinicService
from clinic_agent.store import Store


class MemStore:
    """Just the per-call state, for tools that need nothing else."""

    def __init__(self):
        self.d = {}

    def set_state(self, call_id, key, value):
        self.d[key] = value

    def state(self, call_id, key, default=None):
        return self.d.get(key, default)


@pytest.fixture
def mem_desk():
    """A ClinicService with no EHR and an in-memory state store."""
    return ClinicService(ehr=None, store=MemStore())


@pytest.fixture
def desk(tmp_path):
    """A ClinicService with a real SQLite store and one started call, "c". Returns (service, store)."""
    store = Store(tmp_path / "t.db")
    store.start_call("c")
    return ClinicService(ehr=None, store=store), store
