from umutextstats.cli.command import CommandSpec


def add_arguments(parser):
    parser.add_argument("--config", help="Path to the linguistic YAML configuration")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8020)


def run(args):
    try:
        import uvicorn
        from umutextstats.server.app import create_app
    except ModuleNotFoundError as exc:
        if exc.name not in {"uvicorn", "fastapi"}:
            raise
        raise SystemExit("Install the server extra: python -m pip install -e '.[server]'") from exc
    uvicorn.run(create_app(args.config), host=args.host, port=args.port)


COMMAND = CommandSpec("serve", "Start the UMUTextStats HTTP API", add_arguments, run)
