import unittest
import app as a


class Tests(unittest.TestCase):
    def test_gate_and_rollback(self):
        with a.tempfile.TemporaryDirectory() as d:
            root = a.Path(d)
            model = a.train([(0,1),(1,3)])
            first = a.publish(root, model, [(2,5)])
            with self.assertRaises(ValueError):
                a.publish(root, model, [(2,100)])
            self.assertEqual(a.current(root), first)
            a.publish(root, model, [(2,5)])
            a.activate(root, first["version"])
            self.assertEqual(a.current(root), first)

    def test_api(self):
        from threading import Thread
        from urllib.request import urlopen
        with a.tempfile.TemporaryDirectory() as d, a.ThreadingHTTPServer(("127.0.0.1",0),a.Handler) as srv:
            srv.root = a.Path(d)
            a.publish(srv.root, a.train([(0,1),(1,3)]), [(2,5)])
            t = Thread(target=srv.serve_forever, daemon=True)
            t.start()
            try:
                with urlopen(f"http://127.0.0.1:{srv.server_port}/predict", b'{"x":2}', timeout=4) as res:
                    self.assertEqual(a.json.load(res)["prediction"],5)
            finally:
                srv.shutdown()
                t.join()

    def test_boundary(self):
        with self.assertRaises(ValueError):
            a.predict({}, True)
