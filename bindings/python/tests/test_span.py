"""The span is bound to the one response actually returned."""
import sys
import unittest
from pathlib import Path
from unittest.mock import Mock

sys.path.insert(0, str(Path(__file__).parents[1]))
from annpack import Client


class TraceTests(unittest.TestCase):
    def test_one_retrieval_and_no_plaintext(self):
        client = Client(binary="unused")
        response = {
            "pack": {"root_hash": "root", "name": "docs", "version": "1",
                     "publisher": {"status": "signed", "identity_trusted": False}},
            "results": [{"passage_id": "p", "citation": {"passage_hash": "h"},
                         "rank": 1, "text": "sensitive passage"}],
        }
        client.search = Mock(return_value=response)
        span = Mock()
        result = client.search_with_span("pack", "sensitive query", span, mode="lexical")
        self.assertIs(result, response)
        client.search.assert_called_once_with("pack", "sensitive query", mode="lexical")
        attrs = span.set_attributes.call_args.args[0]
        self.assertEqual(attrs["annpack.root"], "root")
        self.assertEqual(attrs["annpack.passage_hashes"], ["h"])
        self.assertFalse(attrs["annpack.publisher.identity_trusted"])
        self.assertNotIn("sensitive", str(span.mock_calls))
        span.add_event.assert_called_once()


if __name__ == "__main__":
    unittest.main()
