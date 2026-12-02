import json
import os
from pathlib import Path
import socket
import sys
import time
import unittest

LAB = Path(__file__).resolve().parent
SOURCE = LAB / "candidate_source/baseline"
os.environ["DOTENV_FILE"] = str(SOURCE / ".env")
os.chdir(SOURCE)
sys.path.insert(0, str(SOURCE))
attempts = []
def denied(self, address):
    attempts.append(str(address))
    raise AssertionError("Offline regression attempted a network connection")
socket.socket.connect = denied
start = time.perf_counter()
suite = unittest.defaultTestLoader.discover(str(SOURCE / "tests"), pattern="test_*.py")
result = unittest.TextTestRunner(verbosity=2).run(suite)
report = dict(tests=result.testsRun, success=result.wasSuccessful(), seconds=time.perf_counter()-start,
              failures=[str(case) for case, _ in result.failures],
              errors=[str(case) for case, _ in result.errors],
              skipped=[str(case) for case, _ in result.skipped], network_attempts=attempts)
(LAB / "offline_candidate_tests.json").write_text(json.dumps(report, indent=2))
raise SystemExit(0 if result.wasSuccessful() and not attempts else 1)
