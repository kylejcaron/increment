"""Subprocess that evaluates an Ossie model over the shop data with Ossie's own engine."""

import argparse
import json
from pathlib import Path

from ossie_ost import Session


def run(model, data, extra_sql, metrics):
    session = Session(timeout=60, extra=None)
    try:
        for sql in (data.read_text(), extra_sql):
            session.query(sql)
        session.catalog.add_model("shop", model.read_text())
        evaluate = session.functions["executeJson"].fn
        [row] = json.loads(evaluate(session, "shop", json.dumps({"metrics": metrics})))["rows"]
        return row
    finally:
        session.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("model", type=Path, help="an Ossie model named shop")
    parser.add_argument("data", type=Path)
    parser.add_argument("extra_sql", help="statements to run after the data is loaded")
    parser.add_argument("metrics", nargs="+")
    args = parser.parse_args()
    print(json.dumps(run(args.model, args.data, args.extra_sql, args.metrics)))
