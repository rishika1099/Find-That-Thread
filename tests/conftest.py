import pytest

from ftt import synth
from ftt.store import Store


@pytest.fixture(scope="session")
def built(tmp_path_factory):
    root = tmp_path_factory.mktemp("ftt")
    b = synth.write(root / "data", n_noise=600, seed=3)
    store = Store.build(root / "index", b.messages, synth.PEOPLE, synth.NOW, "lsa")
    return b, store


@pytest.fixture(scope="session")
def store(built):
    return built[1]


@pytest.fixture(scope="session")
def questions(built):
    return built[0].questions
