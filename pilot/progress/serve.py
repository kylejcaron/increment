"""Serve the rebuild progress page on this machine only, rebuilding it every minute.

Usage: serve.py [--port N] [--out DIR] [--root WORKTREE] [--scratch DIR]

Each minute build.py runs in a fresh process, so edits to it or to state.json show up on the next
build without a restart. A build that fails leaves the last good page in place; the page itself
then shows that it has stopped updating. After a good build PROGRESS.md is copied to the worktree
root, and the comment lines of the worktree's workspace and of the workspace on the output
directory follow the page's first sentence.
"""

from __future__ import annotations

import argparse
import functools
import http.server
import json
import os
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
PORT = 8377
EVERY = 60  # seconds between builds
COMMENT_EVERY = 600  # least seconds between changes to the workspace comment


def log(message: str) -> None:
    print(f"{time.strftime('%H:%M:%S')}  {message}", flush=True)


class Handler(http.server.SimpleHTTPRequestHandler):
    def end_headers(self) -> None:
        self.send_header("Cache-Control", "no-store")
        super().end_headers()

    def list_directory(self, path: str) -> None:
        self.send_error(404, "No page has been built yet")

    def log_message(self, format: str, *args: object) -> None:
        pass


def build(args: argparse.Namespace) -> str:
    """Run one build and return the page's first sentence; raise when it fails."""
    command = [sys.executable, str(HERE / "build.py"), str(args.out)]
    command += ["--root", str(args.root), "--scratch", str(args.scratch)]
    env = {**os.environ, "PYTHONDONTWRITEBYTECODE": "1"}
    done = subprocess.run(command, capture_output=True, text=True, timeout=EVERY - 10, env=env)
    if done.returncode != 0:
        last = (done.stderr.strip().splitlines() or ["no message"])[-1]
        raise RuntimeError(last)
    return (done.stdout.strip().splitlines() or [""])[-1]


def copy_markdown(args: argparse.Namespace) -> None:
    """Put a copy of PROGRESS.md at the worktree root, replacing it in one step."""
    staged = args.out / ".PROGRESS.md.copy"
    shutil.copyfile(args.out / "PROGRESS.md", staged)
    os.replace(staged, args.root / "PROGRESS.md")


class Comment:
    """Keeps one workspace's comment line on the page's first sentence, at most every ten minutes."""

    def __init__(self, workspace: Path, memory: Path) -> None:
        self.workspace = workspace
        self.memory = memory
        self.orca = shutil.which("orca")
        self.sentence, self.at = "", 0.0
        try:
            kept = json.loads(self.memory.read_text("utf-8"))
            self.sentence, self.at = str(kept["sentence"]), float(kept["at"])
        except (OSError, ValueError, KeyError, TypeError):
            pass

    def follow(self, sentence: str) -> None:
        now = time.time()
        if not self.orca or not sentence or sentence == self.sentence:
            return
        if now - self.at < COMMENT_EVERY:
            return
        command = [self.orca, "worktree", "set", "--worktree", f"path:{self.workspace}"]
        command += ["--comment", sentence, "--json"]
        try:
            done = subprocess.run(command, capture_output=True, timeout=30)
            if done.returncode == 0:
                self.sentence, self.at = sentence, now
                self.memory.write_text(json.dumps({"sentence": sentence, "at": now}), "utf-8")
        except (OSError, subprocess.SubprocessError):
            pass


def keep_building(args: argparse.Namespace, comments: list[Comment], first: str) -> None:
    said, failing = first, False
    while True:
        started = time.monotonic()
        try:
            sentence = build(args)
            copy_markdown(args)
            for comment in comments:
                comment.follow(sentence)
            if failing or sentence != said:
                log(sentence)
            said, failing = sentence, False
        except Exception as error:  # one bad build must never stop the server
            if not failing:
                log(f"build failed; the last good page stays up: {error}")
            failing = True
        time.sleep(max(1.0, EVERY - (time.monotonic() - started)))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    parser.add_argument("--port", type=int, default=PORT)
    parser.add_argument(
        "--out", type=Path, default=Path.home() / ".local/share/increment-rebuild/dashboard/out"
    )
    parser.add_argument("--root", type=Path, default=HERE.parents[1], help="the worktree")
    parser.add_argument(
        "--scratch", type=Path, default=Path.home() / ".local/share/increment-rebuild"
    )
    args = parser.parse_args(argv)
    args.out, args.root = args.out.resolve(), args.root.resolve()
    args.out.mkdir(parents=True, exist_ok=True)
    handler = functools.partial(Handler, directory=str(args.out))
    try:
        server = http.server.ThreadingHTTPServer(("127.0.0.1", args.port), handler)
    except OSError as error:
        print(f"Port {args.port} on this machine is not free: {error}", file=sys.stderr)
        return 1
    comments = [
        Comment(args.root, args.out / ".comment.json"),
        Comment(args.out, args.out / ".comment-home.json"),  # the page's own workspace
    ]
    first = ""
    try:
        first = build(args)
        copy_markdown(args)
        for comment in comments:
            comment.follow(first)
    except Exception as error:  # the last good page is still worth serving
        log(f"first build failed; serving the last good page if there is one: {error}")
    log(f"Rebuild progress: http://127.0.0.1:{args.port}/  (this machine only; Ctrl+C stops it)")
    if first:
        log(first)
    threading.Thread(target=keep_building, args=(args, comments, first), daemon=True).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        log("stopped")
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
