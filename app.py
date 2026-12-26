"""Train, validate and serve versioned linear models on localhost."""
import argparse
import json
import math
import os
import random
import statistics
import tempfile
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path


def train(rows):
    x, y = zip(*rows)
    slope, intercept = statistics.linear_regression(x, y)
    return {"slope": slope, "intercept": intercept}


def predict(model, value):
    if type(value) not in (float, int) or not -100 <= value <= 100:
        raise ValueError("x must be numeric within [-100, 100]")
    return model["slope"] * value + model["intercept"]


def publish(root, model, validation, tolerance=.6):
    mae = statistics.mean(abs(predict(model, x)-y) for x,y in validation)
    if not math.isfinite(mae) or mae > tolerance:
        raise ValueError("Validation gate failed")
    root.mkdir(parents=True, exist_ok=True)
    version = uuid.uuid4().hex
    artifact = dict(model, version=version, validation_mae=mae)
    (root/(version+".json")).write_text(json.dumps(artifact), encoding="utf-8")
    activate(root, version)
    return artifact


def activate(root, version):
    if uuid.UUID(version).hex != version or not (root/(version+".json")).is_file():
        raise ValueError("Unknown release")
    with tempfile.NamedTemporaryFile(dir=root, mode="w", delete=False) as tmp:
        tmp.write(version)
    os.replace(tmp.name, root/"active")


def current(root):
    version = (root/"active").read_text()
    return json.loads((root/(version+".json")).read_text(encoding="utf-8"))


class Handler(BaseHTTPRequestHandler):
    def reply(self, status, obj):
        body = json.dumps(obj).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path != "/health":
            return self.send_error(404)
        self.reply(200, current(self.server.root))

    def do_POST(self):
        if self.path != "/predict":
            return self.send_error(404)
        try:
            n = int(self.headers.get("Content-Length", "0"))
            if not 0 < n <= 4096:
                raise ValueError
            x = json.loads(self.rfile.read(n))["x"]
            model = current(self.server.root)
            result = predict(model, x)
        except (KeyError, ValueError, TypeError):
            return self.reply(400, {"error": "Expected a small JSON object with numeric x"})
        self.reply(200, {"version": model["version"], "prediction": result})


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--serve", action="store_true")
    p.add_argument("--activate")
    p.add_argument("--root", type=Path, default=Path("releases"))
    args = p.parse_args()
    if args.activate:
        activate(args.root, args.activate)
    elif not args.serve or not (args.root/"active").exists():
        rng = random.Random(19)
        data = [(x, 2*x+1+rng.gauss(0,.2)) for x in range(80)]
        publish(args.root, train(data[:60]), data[60:])
    print(current(args.root), flush=True)
    if args.serve:
        with ThreadingHTTPServer(("127.0.0.1", 8080), Handler) as server:
            server.root = args.root
            server.serve_forever()
