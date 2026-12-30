import os

import pytest

# Never call the real Gemini API from tests. An empty value also stops .env from
# setting it, because load_dotenv does not replace existing variables.
os.environ["GOOGLE_API_KEY"] = ""
os.environ["NFL_SEASON"] = "2024"


@pytest.fixture(scope="session")
def api():
    """The real app: real models and real 2024 data."""
    import main

    return main


@pytest.fixture(scope="session")
def client(api):
    from fastapi.testclient import TestClient

    return TestClient(api.app)
