"""What happens when the internet connection drops."""
import huggingface_hub
import pytest
from langchain_core.messages import AIMessage

import agent
import evaluate_answers
import llm_config
import search_models


@pytest.fixture(autouse=True)
def no_waiting(monkeypatch):
    monkeypatch.setattr(search_models.time, "sleep", lambda s: None)
    monkeypatch.setattr(llm_config.time, "sleep", lambda s: None)


@pytest.fixture
def hub(monkeypatch, tmp_path):
    """A stand-in for Hugging Face that drops the connection `drops` times, then works."""
    class Hub:
        drops, downloads = 0, 0

        def snapshot_download(self, repo_id, allow_patterns, cache_dir, local_files_only=False, max_workers=8):
            folder = tmp_path / repo_id
            if local_files_only:
                if not folder.exists():
                    raise FileNotFoundError(repo_id)
                return str(folder)
            assert max_workers == 1
            self.downloads += 1
            (folder / "onnx").mkdir(parents=True, exist_ok=True)
            (folder / "config.json").touch()
            if self.downloads <= self.drops:
                raise RuntimeError("Cannot send a request, as the client has been closed.")
            for name in allow_patterns:
                (folder / name).touch()
            return str(folder)

    hub = Hub()
    monkeypatch.setattr(huggingface_hub, "snapshot_download", hub.snapshot_download)
    return hub


def test_an_interrupted_model_download_is_retried_then_never_repeated(hub, tmp_path):
    hub.drops = 3
    assert search_models._model_folder("org/model") == str(tmp_path / "org/model")
    assert hub.downloads == 4
    search_models._model_folder("org/model")
    assert hub.downloads == 4


def test_a_download_that_never_works_says_what_to_do(hub):
    hub.drops = 99
    with pytest.raises(RuntimeError, match="Check the internet connection and run this again"):
        search_models._model_folder("org/model")
    assert hub.downloads == search_models.DOWNLOAD_ATTEMPTS


@pytest.mark.parametrize("provider, tries", [("openai", 2), ("ollama", 1)])
def test_a_dropped_model_call_gets_one_more_try(monkeypatch, provider, tries):
    monkeypatch.setattr(llm_config, "_plan_chain", lambda role: {"usable": [provider], "source": "test"})
    calls = []

    def dropped(name):
        calls.append(name)
        raise ConnectionError("connection refused")

    with pytest.raises(llm_config.LLMChainError):
        llm_config._run_chain("synthesis", dropped)
    assert len(calls) == tries


def test_the_evaluation_does_not_grade_an_outage(llm, monkeypatch):
    outcomes = iter([ConnectionError("dropped"), AIMessage("119.6")])

    def reply(messages):
        outcome = next(outcomes)
        if isinstance(outcome, Exception):
            raise outcome
        return outcome

    llm.reply = reply
    assert evaluate_answers.ask("q", "d.md", wait=0) == "119.6"
    monkeypatch.setattr(agent, "get_llm_for_role", lambda role: 1 / 0)
    assert evaluate_answers.ask("q", "d.md", attempts=2, wait=0) is None
