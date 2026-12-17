"""Install test: every dependency does one real piece of work on this Python.

An import that succeeds proves little, so each test exercises the feature the project
relies on. Run with: uv run pytest tests/test_dependencies.py
"""

import json
import subprocess
import sys

import pytest
from pg import empty_database, requires_postgres


def test_python_version():
    assert sys.version_info[:2] == (3, 14)


@requires_postgres
def test_psycopg_copies_rows_in_and_reads_jsonb():
    import sqlalchemy as sa

    from chihozhwagroup.db import drop_database

    url = empty_database()
    engine = sa.create_engine(url, poolclass=sa.NullPool)
    try:
        with engine.begin() as connection:
            connection.exec_driver_sql("create table docs (id integer primary key, body jsonb)")
            raw = connection.connection.driver_connection
            with raw.cursor() as cursor, cursor.copy("copy docs from stdin") as copy:
                copy.write_row((1, '{"a": 2}'))
            found = connection.exec_driver_sql("select body -> 'a', body from docs").one()
        assert tuple(found) == (2, {"a": 2})
    finally:
        engine.dispose()
        drop_database(url)


def test_numpy_exact_search():
    import numpy as np

    rng = np.random.default_rng(0)
    matrix = rng.standard_normal((1000, 768), dtype=np.float32)
    matrix /= np.linalg.norm(matrix, axis=1, keepdims=True)
    scores = matrix @ matrix[42]
    assert int(np.argmax(scores)) == 42


def test_bm25s_with_stemmer():
    import bm25s
    import Stemmer

    corpus = [
        "Roaming charges apply outside the home country",
        "Fibre broadband plans and prices",
        "How to raise a support ticket",
    ]
    stemmer = Stemmer.Stemmer("english")
    retriever = bm25s.BM25(k1=1.2, b=0.75)
    retriever.index(bm25s.tokenize(corpus, stopwords="en", stemmer=stemmer))
    query = bm25s.tokenize("roaming charge", stopwords="en", stemmer=stemmer)
    docs, scores = retriever.retrieve(query, k=1)
    assert docs[0, 0] == 0
    assert scores[0, 0] > 0


def test_pydantic_schema_and_validation():
    from pydantic import BaseModel, ValidationError

    class Plan(BaseModel):
        name: str
        monthly_price_pence: int

    schema = Plan.model_json_schema()
    assert schema["required"] == ["name", "monthly_price_pence"]
    assert Plan.model_validate_json('{"name": "Fibre 100", "monthly_price_pence": 2900}')
    with pytest.raises(ValidationError):
        Plan.model_validate_json('{"name": "Fibre 100"}')


def test_pydantic_settings_reads_env(monkeypatch):
    from pydantic_settings import BaseSettings

    class Settings(BaseSettings):
        data_dir: str

    monkeypatch.setenv("DATA_DIR", "/Volumes/Data Drive/support-data")
    assert Settings().data_dir == "/Volumes/Data Drive/support-data"


def test_fastapi_and_httpx():
    from fastapi import FastAPI
    from fastapi.testclient import TestClient

    app = FastAPI()

    @app.get("/health")
    def health() -> dict[str, str]:
        return {"status": "ok"}

    client = TestClient(app)
    assert client.get("/health").json() == {"status": "ok"}
    assert "/health" in client.get("/openapi.json").json()["paths"]


def test_uvicorn_imports():
    import uvicorn

    assert uvicorn.Config(app="x:y").port == 8000


def test_yaml_and_jinja2():
    import jinja2
    import yaml

    facts = yaml.safe_load("plans:\n  - name: Fibre 100\n    price: 29\n")
    text = jinja2.Template("{{ plans[0].name }} costs £{{ plans[0].price }}").render(**facts)
    assert text == "Fibre 100 costs £29"


def test_onnxruntime_cpu_provider():
    import onnxruntime as ort

    assert "CPUExecutionProvider" in ort.get_available_providers()


def test_opentelemetry_span_roundtrip():
    from opentelemetry.sdk.trace import TracerProvider
    from opentelemetry.sdk.trace.export import SimpleSpanProcessor
    from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

    exporter = InMemorySpanExporter()
    provider = TracerProvider()
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    with provider.get_tracer("test").start_as_current_span("retrieve") as span:
        span.set_attribute("k", 5)
    (finished,) = exporter.get_finished_spans()
    assert finished.name == "retrieve"
    assert finished.attributes["k"] == 5


def test_faker_is_seeded():
    from faker import Faker

    first, second = Faker("en_GB"), Faker("en_GB")
    first.seed_instance(7)
    second.seed_instance(7)
    assert first.name() == second.name()


def test_pdf_table_roundtrip(tmp_path):
    import pdfplumber
    from reportlab.lib.pagesizes import A4
    from reportlab.platypus import SimpleDocTemplate, Table, TableStyle

    rows = [["Plan", "Monthly price"], ["Fibre 100", "£29.00"], ["Fibre 500", "£39.00"]]
    table = Table(rows)
    table.setStyle(TableStyle([("GRID", (0, 0), (-1, -1), 0.5, (0, 0, 0))]))
    path = tmp_path / "prices.pdf"
    SimpleDocTemplate(str(path), pagesize=A4).build([table])
    with pdfplumber.open(path) as pdf:
        assert pdf.pages[0].extract_table() == rows


def test_scipy_bootstrap():
    import numpy as np
    from scipy.stats import bootstrap

    correct = np.array([1] * 80 + [0] * 20)
    result = bootstrap((correct,), np.mean, n_resamples=2000, rng=np.random.default_rng(0))
    low, high = result.confidence_interval
    assert low < 0.8 < high


def test_statsmodels_mcnemar():
    from statsmodels.stats.contingency_tables import mcnemar

    result = mcnemar([[60, 5], [25, 10]], exact=True)
    assert result.pvalue < 0.01


def test_sklearn_cohen_kappa():
    from sklearn.metrics import cohen_kappa_score

    assert cohen_kappa_score([1, 0, 1, 1, 0], [1, 0, 1, 1, 0]) == 1.0
    assert cohen_kappa_score([1, 0, 1, 0], [1, 1, 0, 0]) == 0.0


def test_ir_measures_recall_and_ndcg():
    import ir_measures
    from ir_measures import MRR, R, nDCG

    qrels = [ir_measures.Qrel("q1", "d1", 1), ir_measures.Qrel("q1", "d2", 1)]
    run = [
        ir_measures.ScoredDoc("q1", "d3", 3.0),
        ir_measures.ScoredDoc("q1", "d1", 2.0),
        ir_measures.ScoredDoc("q1", "d2", 1.0),
    ]
    scores = ir_measures.calc_aggregate([R @ 2, MRR, nDCG @ 5], qrels, run)
    assert scores[R @ 2] == 0.5
    assert scores[MRR] == 0.5
    assert 0 < scores[nDCG @ 5] < 1


def test_matplotlib_draws_a_png_with_no_display():
    import io

    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure
    from matplotlib.font_manager import findfont

    # The typeface that comes with the library, so a figure does not depend on the machine.
    assert "DejaVuSans" in findfont("DejaVu Sans", fallback_to_default=False)
    fig = Figure(figsize=(2, 1), dpi=100)
    FigureCanvasAgg(fig)
    fig.add_subplot().plot([0, 1], [0, 1])
    held = io.BytesIO()
    fig.savefig(held, format="png", metadata={"Software": None})
    assert held.getvalue().startswith(b"\x89PNG") and b"Software" not in held.getvalue()


def test_duckdb_reads_jsonl(tmp_path):
    import duckdb

    path = tmp_path / "run.jsonl"
    path.write_text("\n".join(json.dumps({"qid": i, "correct": i % 2 == 0}) for i in range(10)))
    rows = duckdb.sql(f"select avg(correct::int) from read_json_auto('{path}')").fetchall()
    assert rows == [(0.5,)]


def test_inspect_ai_runs_an_eval(tmp_path):
    from inspect_ai import Task, eval
    from inspect_ai.dataset import Sample
    from inspect_ai.scorer import match
    from inspect_ai.solver import generate

    task = Task(
        dataset=[Sample(input="Say hello", target="hello")],
        solver=generate(),
        scorer=match(),
    )
    (log,) = eval(task, model="mockllm/model", log_dir=str(tmp_path), display="none")
    assert log.status == "success"
    assert len(log.samples) == 1


def test_hypothesis_and_schemathesis():
    import schemathesis
    from hypothesis import given
    from hypothesis import strategies as st

    @given(st.integers())
    def check(value):
        assert isinstance(value, int)

    check()
    assert schemathesis.__version__


def test_jiwer_word_error_rate():
    import jiwer

    assert jiwer.wer("my broadband is down", "my broadband is down") == 0.0
    assert jiwer.wer("my broadband is down", "my broadband was down") == 0.25


def test_piper_imports():
    from piper import PiperVoice

    assert hasattr(PiperVoice, "load")


def test_sounddevice_finds_portaudio():
    try:
        import sounddevice
    except Exception as error:
        # A machine with no sound server (a hosted test runner) loads PortAudio and then
        # cannot start it. The library was found, which is what this test is about.
        if type(error).__name__ == "PortAudioError" and "connect to server" in str(error):
            pytest.skip("PortAudio loaded, but there is no sound server on this machine")
        raise

    assert "PortAudio" in sounddevice.get_portaudio_version()[1]


def test_locust_runs_in_its_own_process():
    # Locust patches the standard library's networking with gevent when it is imported.
    # Importing it into a process that has already loaded ssl fails, so it is only ever
    # run as its own process, which is also how a load test runs.
    result = subprocess.run(
        [sys.executable, "-c", "from locust import HttpUser, task; print('ok')"],
        capture_output=True,
        check=False,
        text=True,
        timeout=60,
    )
    assert result.stdout.strip() == "ok", result.stderr


def test_phoenix_imports():
    import phoenix

    assert phoenix.__version__
