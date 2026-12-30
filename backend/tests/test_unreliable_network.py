"""What happens when the internet connection drops."""
import httpx
import huggingface_hub
import pytest
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage

import agent
import evaluate_answers
import llm_config
import search_models
from prompts import context_message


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


def chain(monkeypatch, *providers):
    monkeypatch.setattr(llm_config, "_plan_chain", lambda role: {"usable": list(providers), "source": "test"})


def lost():
    """What the OpenAI client raises when a connection can't be opened in time."""
    error = TimeoutError("Request timed out.")
    error.__cause__ = httpx.ConnectTimeout("timed out")
    return error


def test_when_every_connection_drops_the_providers_are_tried_again(monkeypatch):
    chain(monkeypatch, "openai", "groq")
    outcomes = [lost(), lost(), lost(), "answer"]  # openai, groq twice, then openai again

    def attempt(provider):
        outcome = outcomes.pop(0)
        if isinstance(outcome, Exception):
            raise outcome
        return provider, outcome

    assert llm_config._run_chain("synthesis", attempt) == ("openai", "answer")


@pytest.mark.parametrize("error, rounds", [(lost(), 3), (ValueError("invalid api key"), 1)])
def test_only_dropped_connections_are_worth_another_round(monkeypatch, error, rounds):
    chain(monkeypatch, "openai", "groq")
    calls = []

    def attempt(provider):
        calls.append(provider)
        raise error

    with pytest.raises(llm_config.LLMChainError):
        llm_config._run_chain("synthesis", attempt)
    assert calls.count("openai") == rounds


def test_a_request_is_shortened_only_for_the_provider_that_needs_it(monkeypatch):
    chain(monkeypatch, "openai", "groq")
    sent = {}

    class Model:
        def __init__(self, provider):
            self.provider = provider

        def bind_tools(self, tools):
            return self

        def invoke(self, messages):
            sent[self.provider] = messages
            if self.provider == "openai":
                raise ValueError("down")
            return "ok"

    monkeypatch.setattr(llm_config, "_get_cached_text_llm", lambda provider, role: Model(provider))
    messages = [
        SystemMessage("rules" * 200), context_message("c" * 9000), HumanMessage("the question"),
        AIMessage("", tool_calls=[{"name": "search_documents", "args": {}, "id": "1"}]),
        ToolMessage("old" * 4000, tool_call_id="1"), ToolMessage("new" * 4000, tool_call_id="2"),
    ]
    assert llm_config.get_llm_for_role("synthesis").bind_tools([]).invoke(messages) == "ok"
    assert sent["openai"] == messages
    short = sent["groq"]
    assert sum(len(m.content) for m in short) < 18200
    assert short[0] == messages[0] and short[2] == messages[2]
    assert short[1].content.endswith("[shortened]\n</retrieved_context>")
    assert short[5] == messages[5]  # The latest pages stay whole.
