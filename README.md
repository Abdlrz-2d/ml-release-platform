# ML Release Platform

Validate, version and serve linear model artifacts with reversible activation.

## Quick start

Use Python 3.12 from the repository root. The offline demo uses the standard library.

```sh
python app.py
python -m unittest -v
```

Additional example (see prerequisites below):

```sh
python app.py --serve
```

## How it works

The default run creates a local releases directory. Start --serve on loopback port 8080. GET /health reports the active version. POST /predict accepts JSON {"x":2}. Restore a known version with --activate VERSION.

See [app.py](app.py) for `activate` and [test_app.py](test_app.py) for the 3 tests.

## Reference run

A synthetic regression release passes the 0.6 MAE gate with about 0.1214 validation MAE.

## Scope

Local demonstration only. No authentication, TLS or distributed registry. Use one release writer.
