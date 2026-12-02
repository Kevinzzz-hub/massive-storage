import io
import json
import tempfile
import unittest
import urllib.error
from pathlib import Path
from local_services.cloud_generation import CloudGeneration
from scripts import bailian_api as api


class ErrorOpener:
    def __init__(self, body):
        self.body = body
        self.calls = 0

    def open(self, request, timeout):
        self.calls += 1
        raise urllib.error.HTTPError(request.full_url, 400, 'Rejected', {}, io.BytesIO(self.body))


class CloudHttpDiagnosticsTests(unittest.TestCase):
    def execute_error(self, body):
        with tempfile.TemporaryDirectory() as directory:
            opener = ErrorOpener(body)
            client = CloudGeneration(directory, lambda: {
                'base_url': api.LEGACY_BASE_URL, 'model': api.MODEL, 'api_key': 'mock-private-key'
            }, opener, output_cap=64)
            client.records_dir = Path(directory) / 'records'
            with self.assertRaisesRegex(ValueError, 'no automatic retry') as caught:
                client.complete([{'role': 'user', 'content': 'Original evidence'}])
            ledger = json.loads(client.budget_path.read_text())
            self.assertEqual(opener.calls, 1)
            self.assertEqual(len(ledger['events']), 1)
            event = ledger['events'][0]
            self.assertEqual(event['state'], 'error_cost_unknown')
            self.assertEqual(ledger['charged_or_reserved_micro_rmb'], event['reserved_micro_rmb'])
            self.assertFalse(client.records_dir.exists())
            return str(caught.exception), event

    def test_arrearage_reason_is_recorded_without_releasing_reservation(self):
        message, event = self.execute_error(json.dumps({'error': {
            'code': 'Arrearage', 'message': 'Access denied, please make sure your account is in good standing.'
        }}).encode())
        self.assertEqual(event['provider_error_code'], 'Arrearage')
        self.assertIn('Access denied', message)

    def test_private_key_in_provider_message_is_redacted_and_detail_is_bounded(self):
        message, event = self.execute_error(json.dumps({'error': {
            'code': 'InvalidParameter', 'message': 'mock-private-key ' + 'a' * 900
        }}).encode())
        self.assertNotIn('mock-private-key', message)
        self.assertNotIn('mock-private-key', event['provider_error_message'])
        self.assertIn('[REDACTED]', message)
        self.assertLessEqual(len(event['provider_error_message']), 512)

    def test_non_json_error_is_not_exposed_or_retried(self):
        message, event = self.execute_error(b'<html>mock-private-key private details</html>')
        self.assertNotIn('private details', message)
        self.assertNotIn('mock-private-key', message)
        self.assertNotIn('provider_error_message', event)


if __name__ == '__main__':
    unittest.main()