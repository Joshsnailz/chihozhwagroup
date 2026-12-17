# World and mock API

**Files:** [`src/chihozhwagroup/mockdata.py`](https://github.com/Joshsnailz/chihozhwagroup/blob/develop/src/chihozhwagroup/mockdata.py),
[`src/chihozhwagroup/db.py`](https://github.com/Joshsnailz/chihozhwagroup/blob/develop/src/chihozhwagroup/db.py),
[`src/chihozhwagroup/seed.py`](https://github.com/Joshsnailz/chihozhwagroup/blob/develop/src/chihozhwagroup/seed.py),
[`src/chihozhwagroup/api.py`](https://github.com/Joshsnailz/chihozhwagroup/blob/develop/src/chihozhwagroup/api.py),
[`migrations/`](https://github.com/Joshsnailz/chihozhwagroup/tree/develop/migrations)

## Purpose

The *world* is the invented telecom's customers and their accounts: 10,000 mock customers
with their mobile lines, broadband services, bills, outages and tickets, generated from
the facts and one seed. The *mock API* is the set of tools a support agent can call on
that world (16 of them), with the rules that matter enforced in the API, where a model
cannot talk its way past them.

## How it fits together

```mermaid
flowchart LR
    F["facts/"] --> MD["mockdata: customers, lines,<br/>bills, outages, tickets"]
    MD --> SEED["seed"] --> DB[("PostgreSQL<br/>schema world")]
    DB --> API["api.create_app: 16 tools"]
    AG["The agent (model decisions)"] -->|"POST /tools/NAME<br/>with a session token"| API
    CUST["Customer's side: buttons,<br/>test harness"] -->|"/harness/* routes,<br/>key the model never has"| API
    API --> LOG[("tool_calls log:<br/>every call, refused or not")]
```

## The code

Identifiers that could belong to a real person are made impossible on purpose: phone
numbers start with 06, a range not in use in the UK, postcodes start with X, which no UK
postcode area does, and email addresses are at `example.com`.

[`src/chihozhwagroup/mockdata.py`](https://github.com/Joshsnailz/chihozhwagroup/blob/develop/src/chihozhwagroup/mockdata.py) · `Builder.phone_number`

```python
def phone_number(self) -> str:
    while True:
        number = f"06{self.rng.randint(0, 999_999_999):09d}"
        if number not in self.used_numbers:
            self.used_numbers.add(number)
            return f"{number[:5]} {number[5:]}"
```

Each tool is defined once. Its Pydantic arguments give both the HTTP route's validation
and the signature the model is shown. A tool that changes the service has an `execute`
that runs only when the customer confirms:

[`src/chihozhwagroup/api.py`](https://github.com/Joshsnailz/chihozhwagroup/blob/develop/src/chihozhwagroup/api.py) · `Tool`

```python
@dataclass(frozen=True)
class Tool:
    name: str
    description: str
    arguments: type[Arguments]
    handler: Callable[[Context, Any], dict]
    needs_identity_check: bool = True
    # A tool with `execute` changes the customer's service. `handler` then only checks
    # the request and describes it, and `execute` runs when the customer confirms.
    execute: Callable[[Context, Any], dict] | None = None
    # Whether the service is, right now, as this request asks. It is read from the service
    # and not from the record of earlier requests, because another conversation may have
    # changed it since. None is for a tool that adds something (an order, a visit).
    stands: Callable[[Context, Any], bool] | None = None
```

One tool, as declared:

[`src/chihozhwagroup/api.py`](https://github.com/Joshsnailz/chihozhwagroup/blob/develop/src/chihozhwagroup/api.py) · `TOOLS`

```python
Tool(
    "set_roaming",
    "Switch roaming on or off for a mobile line. The customer has to confirm it.",
    SetRoaming,
    check_set_roaming,
    execute=do_set_roaming,
    stands=roaming_stands,
),
```

The customer's own decision on a waiting change comes through a route that is not a tool.
A session of another customer is answered as if there were no change, and the rules are
checked again at the moment of the change:

[`src/chihozhwagroup/api.py`](https://github.com/Joshsnailz/chihozhwagroup/blob/develop/src/chihozhwagroup/api.py) · `decide`

```python
session = session_for(authorization)
action = service.db.execute(
    "select * from pending_actions where confirmation_id = ?", (confirmation_id,)
).fetchone()
if (
    session is None
    or action is None
    or not session["verified"]
    or action["customer_id"] != session["customer_id"]
):
    return refuse(404, "confirmation_not_found", "No such pending change here.")
```

and, once the customer has said yes:

[`src/chihozhwagroup/api.py`](https://github.com/Joshsnailz/chihozhwagroup/blob/develop/src/chihozhwagroup/api.py) · `decide`

```python
tool = TOOLS[action["tool"]]
assert tool.execute is not None
ctx = Context(service, session)
args = tool.arguments.model_validate(action["arguments"])
try:
    tool.handler(ctx, args)  # the rules are checked again at the moment of change
    result = tool.execute(ctx, args)
except ToolError as error:
    return refuse(error.status, error.code, error.message)
```

Each evaluation run that changes the world gets a database of its own, a full copy made
by PostgreSQL:

[`src/chihozhwagroup/db.py`](https://github.com/Joshsnailz/chihozhwagroup/blob/develop/src/chihozhwagroup/db.py) · `run_database`

```python
def run_database(run: str, source_url: str | None = None, replace: bool = False) -> str:
    """A database of its own for an evaluation run, cloned from `source_url` (by default the
    app's database, which must be seeded and not in use), and its URL.

    It is named by `run_database_name`, so the same run name gives the same database. What
    the run's tools change stays in it. With `replace` an existing one is dropped first;
    without, an existing one stops the call, so a finished run is never written over.
    """
    source = source_url or config.database_url()
    name = run_database_name(run)
    target = with_database(source, name)
    if database_exists(with_database(source, "postgres"), name):
        if not replace:
            raise SystemExit(f"The run database {name} exists already.")
        drop_database(target)
    return clone_database(source, name)
```

## How to run it

The API has no command of its own: the chat server, every evaluation run and the tests
make it in process with `create_app(url, facts_dir, harness_key)`. To fill a database and
to check what a seed would generate:

```bash
uv run python -m chihozhwagroup.seed
uv run python -m chihozhwagroup.mockdata
```

## Settings

| Setting | Default | What it does |
|---|---|---|
| `seed --customers` | 10,000 | How many mock customers |
| `seed --seed` | 20261201 | The seed the world is generated from |
| `seed --template NAME` | none | Also copy the seeded database as a template for run databases |
| `seed --cascade` | off | Also empty tables that point at the world |
| Identity check | `facts/` | Details needed and attempts allowed come from the policies `identity-check` and `failed-identity-check` |

## Design decisions

- [8. The model cannot confirm a change or choose the customer](../adr/0008-the-model-cannot-confirm-a-change-or-choose-the-customer.md)
- [14. PostgreSQL as the only database, with a clone for each evaluation run](../adr/0014-postgresql-only-with-a-clone-for-each-run.md)

## Tests

`tests/test_api.py` covers the rules: for example
`test_no_tool_takes_a_customer_id_or_confirms_a_change`,
`test_account_tools_need_the_identity_check` and
`test_tool_list_matches_what_the_model_is_shown`. `tests/test_mockdata.py` pins a hash
of the default generated world, so a change to it cannot pass unnoticed.
`tests/test_db.py` and `tests/test_seed.py` cover the schemas, the clones and the seed.

```bash
uv run pytest tests/test_api.py tests/test_mockdata.py tests/test_db.py tests/test_seed.py
```

## Limits

- Names come from Faker and may match real names by chance.
- Whoever can open a session for a customer can lock that customer out with three wrong
  guesses until the check is passed elsewhere or unlocked (stated in `failed_attempts`).
- A hand-over and ticket creation need no confirmation, so a planted instruction can
  cause a hand-over ([threat model](../threat-model.md)).
- A clone is a full copy on disk for as long as a run lasts, and it can be made only
  while nobody else is connected to the source database, so the chat server is stopped
  before a run.
