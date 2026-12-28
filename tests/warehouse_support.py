"""The warehouse that the tests use: DuckDB in memory, or PostgreSQL where INCR_TEST_POSTGRES is set."""

import atexit
import os
import uuid

import ibis

URL = "INCR_TEST_POSTGRES"  # such as postgresql://me@localhost:5432/increment_test
POSTGRES = URL in os.environ


def connect() -> ibis.BaseBackend:
    """A new and empty warehouse. In PostgreSQL that is a schema of its own, gone when the tests end;
    its clock is New York's, so that a time read on the clock of the session shows.
    """
    if not POSTGRES:
        return ibis.duckdb.connect()
    con = ibis.connect(os.environ[URL])
    for command in (
        f"SET search_path TO {new_schema(con)}",
        "SET TIME ZONE 'America/New_York'",
    ):
        con.raw_sql(command).close()
    con.con.commit()
    return con


def new_schema(con: ibis.BaseBackend) -> str:
    """The name of a new schema, which a server that outlives the tests loses when they end."""
    name = f"incr_{uuid.uuid4().hex}"
    con.create_database(name)
    if POSTGRES:
        atexit.register(_drop, con, name)  # which also keeps the connection open until then
    return name


def _drop(used: ibis.BaseBackend, name: str) -> None:
    used.disconnect()
    con = ibis.connect(os.environ[URL])
    con.raw_sql(f"DROP SCHEMA IF EXISTS {name} CASCADE").close()
    con.con.commit()
    con.disconnect()
