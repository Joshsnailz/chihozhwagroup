# Install

## 1. The project's environment

From the repository's root:

```bash
uv sync --all-groups
```

This creates `.venv/` with Python 3.14 and every dependency group in `pyproject.toml`:
the runtime packages, and the groups `dev` (tests, lint, types), `data` (the PDF writer
and the name generator for the mock customers), `eval` (statistics), `voice` and `ops`
(the load test and the trace viewer). The lockfile pins every version.

## 2. The two database settings

PostgreSQL is the only database
([decision record 14](../adr/0014-postgresql-only-with-a-clone-for-each-run.md)). Two
settings say where it is. Each can be set in the environment or in a `.env` file beside
`pyproject.toml` (never committed), and each is a URL of the form
`postgresql+psycopg://user:password@host:port/name`.

| Setting | What it is |
|---|---|
| `CHIHOZHWA_DATABASE_URL` | The database that holds the mock customers, the knowledge base and the app's own tables. It has to exist (create an empty one with PostgreSQL's own tools). The project fills it. |
| `CHIHOZHWA_TEST_DATABASE_URL` | A database the tests connect through. They keep nothing in it: each test makes scratch databases named `chihozhwa_t_` and a random part on that server and drops them, so the role needs the right to create databases. Without it, the tests that need a database are skipped. |

The code reads them in one place:

[`src/chihozhwagroup/config.py`](https://github.com/Joshsnailz/chihozhwagroup/blob/develop/src/chihozhwagroup/config.py) · `Settings`

```python
class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="CHIHOZHWA_", env_file=ENV_FILE, extra="ignore")

    data_dir: Path = Path("data")
    # PostgreSQL, as `postgresql+psycopg://user:password@host:port/name`. Never printed.
    database_url: str | None = None
    test_database_url: str | None = None
```

## 3. The data folder

Everything the project builds or measures (the knowledge-base files, the question sets,
run folders, labels, downloaded model files) goes into one folder, set by
`CHIHOZHWA_DATA_DIR`. Without it, the folder is `data/` in the repository, which git
ignores. A path on the command line that starts with `data/` means "inside the data
folder", wherever that is.

## 4. The reranker

The chat server and the agent's evaluation runners search with keyword search and a
reranker (a small model that re-orders the best 50 pages; see
[Retrieval](../concepts/retrieval.md)). Fetch it once:

```bash
uv run python scripts/fetch_reranker.py cross-encoder/ms-marco-MiniLM-L6-v2 --revision 233902d25c44 --out data/models/ms-marco-MiniLM-L6-v2
```

The revision is a commit of the model's repository, so the same command fetches the
same files later. Beside the two files (`model.onnx`, `tokenizer.json`) the script
writes a `SOURCE` note with the repository, the revision and each file's hash, and a
reranked run's record keeps that note. Nothing fetched is put in the repository.

## 5. The model

Pull the chat model with Ollama (`ollama pull qwen3:8b`) and leave Ollama running. The
other models in [Prerequisites](prerequisites.md) are needed only for the steps named
there.

## Next

[First run](first-run.md): fill the database and talk to the agent.
