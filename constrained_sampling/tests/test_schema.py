import unittest

from constrained_sampling.schema import FiniteSchemaCompiler, SchemaCompilationError


class FiniteSchemaCompilerTests(unittest.TestCase):
    def test_compiles_closed_object_to_dfa(self) -> None:
        schema = {
            "type": "object",
            "properties": {
                "color": {"enum": ["red", "blue"]},
                "visible": {"type": "boolean"},
            },
            "required": ["color"],
            "additionalProperties": False,
        }
        compiler = FiniteSchemaCompiler()
        values = compiler.enumerate_values(schema)
        self.assertEqual(len(values), 6)
        recognizer = compiler.compile(schema)

        state = recognizer.initial_state()
        state = recognizer.advance(state, b'{"color":"red","visible":true}')
        self.assertIsNotNone(state)
        self.assertTrue(recognizer.is_accepting(state))
        self.assertIsNone(
            recognizer.advance(recognizer.initial_state(), b'{"color":"green"}')
        )

    def test_compiles_fixed_array(self) -> None:
        schema = {
            "type": "array",
            "items": {"enum": [0, 1]},
            "minItems": 2,
            "maxItems": 2,
        }
        self.assertEqual(
            FiniteSchemaCompiler().enumerate_values(schema),
            ([0, 0], [0, 1], [1, 0], [1, 1]),
        )

    def test_rejects_infinite_schema(self) -> None:
        with self.assertRaises(SchemaCompilationError):
            FiniteSchemaCompiler().compile({"type": "string"})

    def test_enforces_expansion_limit(self) -> None:
        schema = {
            "type": "array",
            "items": {"enum": [0, 1]},
            "minItems": 4,
            "maxItems": 4,
        }
        with self.assertRaises(SchemaCompilationError):
            FiniteSchemaCompiler(max_variants=8).compile(schema)


if __name__ == "__main__":
    unittest.main()

