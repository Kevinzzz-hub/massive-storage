import json
import os
from pathlib import Path
import socket
import sys
import time
import unittest

LAB = Path(__file__).resolve().parent
SOURCE = LAB / "execution_source/baseline"
os.environ["DOTENV_FILE"] = str(SOURCE / ".env")
os.chdir(SOURCE)
sys.path.insert(0, str(SOURCE))
sys.path.insert(0, str(LAB))
attempts = []
def denied(self, address):
    attempts.append(str(address))
    raise AssertionError("Offline regression attempted a network connection")
socket.socket.connect = denied
start = time.perf_counter()
suite = unittest.TestSuite()
suite.addTests(unittest.defaultTestLoader.discover(str(SOURCE / "tests"), pattern="test_*.py"))
for leaf in ("test_structural_execution.py", "test_compare_execution_indexes.py"):
    path = LAB / leaf
    if not path.is_file():
        raise FileNotFoundError("Expected new tests are not ready: " + leaf)
    import importlib.util
    spec = importlib.util.spec_from_file_location(path.stem, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[path.stem] = module
    spec.loader.exec_module(module)
    suite.addTests(unittest.defaultTestLoader.loadTestsFromModule(module))
result = unittest.TextTestRunner(verbosity=2).run(suite)
record = dict(tests=result.testsRun, success=result.wasSuccessful(),
              seconds=time.perf_counter()-start,
              failures=[str(case) for case, _ in result.failures],
              errors=[str(case) for case, _ in result.errors],
              skipped=[str(case) for case, _ in result.skipped], network_attempts=attempts)
(LAB / "offline_execution_tests.json").write_text(json.dumps(record, indent=2))
print(json.dumps(record, indent=2))
raise SystemExit(0 if result.wasSuccessful() and not attempts else 1)
