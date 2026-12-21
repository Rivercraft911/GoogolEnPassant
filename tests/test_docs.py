"""Small fixtures for the offline guide and results check."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from tools.check_docs import check, INDEX, RESULTS


class Documentation(unittest.TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name).resolve()
        self.files = set()

    def add(self, name, body=""):
        path = self.root / name
        path.parent.mkdir(exist_ok=True, parents=True)
        path.write_text(body, encoding="utf-8")
        self.files.add(Path(name))

    def issues(self):
        return check(self.root, self.files)[0]

    def test_local_routes(self):
        self.add("README.md", "[Guide](docs/) [External](https://example.org/)")
        self.add("docs/README.md", "[Studies](models/versions.md#r%C3%A9sults-1)")
        self.add(INDEX, "# Résults\n## Résults\n"
                 "| [V1](../../benchmarks/results/v1.json) |\n"
                 "| [V1 confirmation](#résults) |\n")
        self.add(RESULTS / "v1.json")
        self.assertEqual(self.issues(), [])

    def test_broken_references(self):
        self.add("README.md", "[Link](docs/models/versions.md#missing)")
        self.add(INDEX, "# Results\n| [V2](unknown.md) |\n[File](../../../outside.md)")
        self.add(RESULTS / "omitted.csv")
        self.add("docs/detached.md", "[Isolated](../benchmarks/results/omitted.csv)")
        issues = self.issues()
        for problem in ("matching heading", "unknown.md", "leaves the checkout",
                        "study number", "detached.md", "omitted.csv"):
            self.assertTrue(any(problem in issue for issue in issues), problem)
