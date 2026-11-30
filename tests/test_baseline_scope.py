"""Runtime and packaging boundaries of the reusable Kordoc baseline."""
import ast
from pathlib import Path
import unittest

ROOT = Path(__file__).resolve().parents[1]


class BaselineScopeTest(unittest.TestCase):
    def test_runtime_does_not_depend_on_excluded_applications(self):
        files = [ROOT / 'server.py']
        for directory in ('rag_pipeline', 'routers'):
            files.extend((ROOT / directory).rglob('*.py'))
        for path in files:
            with self.subTest(path=path.relative_to(ROOT)):
                tree = ast.parse(path.read_text(encoding='utf-8-sig'))
                for node in ast.walk(tree):
                    if isinstance(node, ast.Import):
                        modules = [alias.name for alias in node.names]
                    elif isinstance(node, ast.ImportFrom):
                        modules = [node.module or '']
                    else:
                        continue
                    self.assertFalse(any(set(module.lower().split('.')) & {'evaluation', 'spacein'} for module in modules))
        self.assertFalse((ROOT / 'evaluation').exists())

    def test_docker_context_excludes_host_node_dependencies(self):
        rules = (ROOT / '.dockerignore').read_text(encoding='utf-8').splitlines()
        self.assertIn('**/node_modules/', rules)

    def test_local_documentation_and_test_sources_are_ignored(self):
        rules = (ROOT / '.gitignore').read_text(encoding='utf-8').splitlines()
        self.assertIn('/docs/', rules)
        self.assertIn('**/src/test/', rules)


if __name__ == '__main__':
    unittest.main()
