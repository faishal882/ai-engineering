import unittest

from constrained_sampling.json_parser import JsonPrefixRecognizer


class JsonPrefixRecognizerTests(unittest.TestCase):
    def setUp(self) -> None:
        self.parser = JsonPrefixRecognizer()

    def consume(self, value: bytes):
        state = self.parser.initial_state()
        for byte in value:
            state = self.parser.advance(state, bytes([byte]))
            self.assertIsNotNone(state, value)
        return state

    def test_accepts_complete_json_values(self) -> None:
        values = (
            b'{}',
            b'[]',
            b'{"name":"Ada","active":true,"scores":[1,-2.5e3,null]}',
            b' "escaped\\ntext" ',
        )
        for value in values:
            with self.subTest(value=value):
                self.assertTrue(self.parser.is_accepting(self.consume(value)))

    def test_keeps_incomplete_prefixes_alive(self) -> None:
        for value in (b'{"x"', b'[1,', b'tru', b'-1.2e', b'"\\u12'):
            with self.subTest(value=value):
                self.assertIsNotNone(self.consume(value))

    def test_rejects_impossible_prefixes(self) -> None:
        for value in (b'{]', b'[1,]', b'01', b'trX', b'"\\q"', b'true false'):
            state = self.parser.initial_state()
            for byte in value:
                next_state = self.parser.advance(state, bytes([byte]))
                if next_state is None:
                    break
                state = next_state
            else:
                self.fail(f"expected an invalid transition for {value!r}")

    def test_accepts_utf8_split_across_transitions(self) -> None:
        state = self.parser.advance(self.parser.initial_state(), b'"\xe2')
        self.assertIsNotNone(state)
        state = self.parser.advance(state, b'\x82\xac"')
        self.assertIsNotNone(state)
        self.assertTrue(self.parser.is_accepting(state))


if __name__ == "__main__":
    unittest.main()

