"""The warehouse that the tests use: DuckDB in memory, PostgreSQL where INCR_TEST_POSTGRES is set, or
the Snowflake or BigQuery that INCR_TEST_CLOUD names.

`-m cloud` picks the tests that reach every construct of the SQL in few queries, on any of them.
"""

import os
import uuid

import ibis

URL = "INCR_TEST_POSTGRES"  # such as postgresql://me@localhost:5432/increment_test
CLOUD = "INCR_TEST_CLOUD"  # snowflake or bigquery, with the secrets of warehouse-backends.yml
WAREHOUSE = os.environ.get(CLOUD) or ("postgres" if URL in os.environ else "duckdb")
POSTGRES, SNOWFLAKE, BIGQUERY = (
    WAREHOUSE == name for name in ("postgres", "snowflake", "bigquery")
)
ZONE = "UTC" if BIGQUERY else "Asia/Kolkata"  # of a column of times; BigQuery holds no other

_made: list[tuple[ibis.BaseBackend, str]] = []  # each new schema, and the connection it is for
_sent: list[str] = []  # every statement for a cloud


def connect() -> ibis.BaseBackend:
    """A new and empty warehouse. On a server that is a schema of its own, gone when the tests end;
    PostgreSQL's clock is New York's, so that a time read on the clock of the session shows.
    """
    con = _open()
    if POSTGRES:
        for command in (
            f"SET search_path TO {new_schema(con)}",
            "SET TIME ZONE 'America/New_York'",
        ):
            con.raw_sql(command).close()
        con.con.commit()
    elif SNOWFLAKE:
        con.raw_sql(f"USE SCHEMA {new_schema(con)}").close()
    elif BIGQUERY:
        con.set_database(new_schema(con))
    return con


def new_schema(con: ibis.BaseBackend) -> str:
    """The name of a new schema, which a server that outlives the tests loses when they end."""
    name = f"incr_{uuid.uuid4().hex}"
    name = name.upper() if SNOWFLAKE else name  # as what is written without quotes
    if WAREHOUSE != "duckdb":
        _made.append((con, name))
    if SNOWFLAKE:
        here = con.current_database  # a new schema becomes the current one
        con.raw_sql(f"CREATE TRANSIENT SCHEMA {name}").close()
        if here:
            con.raw_sql(f'USE SCHEMA "{here}"').close()
    elif BIGQUERY:  # what a run that was killed leaves is empty after a day
        con.raw_sql(f"CREATE SCHEMA {name} OPTIONS (default_table_expiration_days = 1)")
    else:
        con.create_database(name)
    return name


def opened() -> int:
    """How many schemas were made so far; `close_since` takes it."""
    return len(_made)


def close_since(count: int) -> None:
    """Close the connections made after `count`; a server takes only so many at once."""
    for used, _name in _made[count:]:
        used.disconnect()


def drop_all() -> None:
    """Drop every schema that was made; conftest.py calls it when the tests end, however they do."""
    if not _made:
        return
    for used, _name in _made:
        used.disconnect()
    con, failed = _open(), []
    while _made:
        _used, name = _made.pop()
        try:
            done = con.raw_sql(f"DROP SCHEMA IF EXISTS {name} CASCADE")
            if not BIGQUERY:
                done.close()
            if POSTGRES:
                con.con.commit()
        except Exception as fault:  # the others must go too
            failed.append(f"{name}: {fault}")
    con.disconnect()
    if _sent:
        print(f"\n{len(_sent)} statements were sent to {WAREHOUSE}, those of Ibis's loads apart")
    if failed:
        raise RuntimeError("schemas are left: " + "; ".join(failed))


def _open() -> ibis.BaseBackend:
    """A connection to the server's own schema."""
    if WAREHOUSE == "duckdb":
        return ibis.duckdb.connect()
    if POSTGRES:
        return ibis.connect(os.environ[URL])
    if not (SNOWFLAKE or BIGQUERY):
        raise RuntimeError(f"{CLOUD} is snowflake or bigquery, not {WAREHOUSE!r}")
    con = _snowflake() if SNOWFLAKE else _bigquery()
    send = con.raw_sql

    def raw_sql(query: object, *given: object, **options: object) -> object:
        """Pytest shows what was printed beside a test that failed."""
        text = query if isinstance(query, str) else query.sql(con.dialect)
        _sent.append(text)
        print(f"{text};\n")
        return send(query, *given, **options)

    con.raw_sql = raw_sql
    return con


def _secrets(*names: str) -> list[str]:
    """What the workflow is given, by the same names; without one of them nothing may pass."""
    if lacking := [name for name in names if not os.environ.get(name)]:
        raise RuntimeError(f"{CLOUD}={WAREHOUSE} needs {', '.join(lacking)}")
    return [os.environ[name] for name in names]


def _snowflake() -> ibis.BaseBackend:
    from cryptography.hazmat.primitives import serialization

    names = ("account", "user", "warehouse", "database", "schema", "private_key")
    given = _secrets(*(f"INCREMENT_TEST_SNOWFLAKE_{name.upper()}" for name in names))
    *given, key = given
    phrase = os.environ.get("INCREMENT_TEST_SNOWFLAKE_PRIVATE_KEY_PASSPHRASE")
    key = serialization.load_pem_private_key(key.encode(), phrase.encode() if phrase else None)
    return ibis.snowflake.connect(
        **dict(zip(names, given, strict=False)),
        private_key=key.private_bytes(
            encoding=serialization.Encoding.DER,
            format=serialization.PrivateFormat.PKCS8,
            encryption_algorithm=serialization.NoEncryption(),
        ),
        create_object_udfs=False,  # Ibis's own functions, which incr does without
        enable_server_session_keep_alive_auto_detection=True,  # its default; unset, it warns
    )


def _bigquery() -> ibis.BaseBackend:
    names = ("INCREMENT_TEST_BIGQUERY_PROJECT", "INCREMENT_TEST_BIGQUERY_DATASET")
    project, dataset, _key = _secrets(*names, "GOOGLE_APPLICATION_CREDENTIALS")
    return ibis.bigquery.connect(project_id=project, dataset_id=dataset)
