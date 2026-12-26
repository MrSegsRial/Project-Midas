import argparse
import threading
import time
from pathlib import Path

from .collect import collect
from .db import connect


def main():
    p = argparse.ArgumentParser(prog="python -m sentinel")
    p.add_argument(
        "action",
        choices=[
            "collect",
            "watch",
            "serve",
            "start",
            "reactions",
            "prepare",
            "smoke",
            "stats",
        ],
    )
    p.add_argument("--root", type=Path, default=Path("runs/sentinel"))
    p.add_argument("--only", help="comma-separated providers")
    p.add_argument("--detail-start", default="2024-01-01")
    p.add_argument("--offline", action="store_true")
    p.add_argument("--every", type=int, default=1800)
    p.add_argument("--interval", type=float, default=1.1)
    p.add_argument("--cache-days", type=int, default=60)
    p.add_argument("--cache-mb", type=int, default=160)
    p.add_argument("--port", type=int, default=8765)
    p.add_argument("--open", action="store_true")
    p.add_argument(
        "--assets",
        nargs="+",
        choices=["BTCUSDT", "XAUUSD", "EURUSD", "ETHUSDT"],
        default=["BTCUSDT", "XAUUSD"],
    )
    p.add_argument("--horizons", type=int, nargs="+", default=[1, 4, 16, 96])
    args = p.parse_args()
    root = args.root
    if root == Path("runs/sentinel"):
        from .seed import restore

        restore(root)
    db = connect(root)

    if args.action in ("collect", "watch", "start"):
        from .guard import lease

        lock = lease(root)

    def poll():
        while True:
            collect(
                root,
                args.only,
                detail_start=args.detail_start,
                offline=args.offline,
                interval=args.interval,
                days=args.cache_days,
                mb=args.cache_mb,
            )
            if args.action == "collect":
                return
            time.sleep(max(900, args.every))

    if args.action in ("watch", "collect"):
        poll()
    elif args.action in ("start", "serve"):
        from .server import serve

        if args.action == "start":
            threading.Thread(target=poll, daemon=True).start()
        serve(root, args.port, args.open, args.action == "start" and not args.offline)
    elif args.action == "stats":
        for q in (
            "SELECT series,count(*),min(day),max(day) FROM observations GROUP BY series",
            """SELECT source,kind,count(*),count(anchor),count(actual),min(day),max(day)
          FROM events LEFT JOIN releases ON event=id GROUP BY source,kind""",
            "SELECT * FROM providers",
        ):
            for row in db.execute(q):
                print(*row)
        print("Bytes", sum(f.stat().st_size for f in root.rglob("*") if f.is_file()))
    else:
        db.execute("BEGIN")
        for asset in args.assets:
            if args.action == "reactions":
                from .reactions import analyze

                analyze(db, root, asset)
            elif args.action == "smoke":
                from .dataset import smoke

                smoke(root, asset)
            else:
                from .dataset import prepare

                prepare(db, root, asset, args.horizons)
    db.close()


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        pass
