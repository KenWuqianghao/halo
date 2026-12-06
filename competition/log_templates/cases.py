"""Build single-line log recovery examples from pinned Python projects."""

import argparse
import ast
import json
import re
import shutil
import tarfile
import tempfile
import urllib.request
from collections import defaultdict, deque
from dataclasses import dataclass
from difflib import SequenceMatcher
from itertools import pairwise
from pathlib import Path
from random import Random

PLACEHOLDER = "<*>"
LEVELS = {"debug", "info", "warning", "warn", "error", "exception", "critical", "fatal"}
PERCENT_FIELD = re.compile(r"%%|%[-+#0 ]?\d*(?:\.\d+)?([diouxXeEfFgGcrsa])")
BASELINE = re.compile(
    r"https?://[\w./?=&%-]*[\w/%]|"
    r"(?<!\w)/(?:[\w.-]+/)*[\w.-]*[\w]|"
    r"\b[0-9a-f]{8}(?:-[0-9a-f]{4}){3}-[0-9a-f]{12}\b|"
    r"\b(?:\d{1,3}\.){3}\d{1,3}\b|"
    r"\b0x[\da-f]+\b|"
    r"(?<![\w.])-?\d+(?:\.\d+)?(?!\w)",
    re.IGNORECASE,
)
SKIP_DIRS = {"tests", "test", "examples", "docs", "vendor", "_vendor", "venv", "benchmarks"}
WORDS = {
    "train": ("alder", "bee", "cedar", "dawn", "elm", "fern", "grove", "hill", "iris", "juniper"),
    "dev": ("birch", "canyon", "daisy", "fjord", "gale", "lichen", "marsh", "nest", "pine", "quartz"),
    "test": ("ash", "bloom", "cobalt", "dune", "flint", "lake", "maple", "orange", "river", "spruce"),
}
ROW_COUNTS = {"train": 768, "dev": 96, "test": 192}
ALLOWED_LICENSES = {"BSD-3-Clause", "BSD-2-Clause", "MIT", "Apache-2.0"}
PROMPT = (
    "Recover the log template by replacing runtime values with <*>. "
    "Preserve every literal, including punctuation. If the message is fixed, copy it.\n\n"
    "Log: "
)


@dataclass(frozen=True)
class Format:
    """Literal segments around each variable, with one conversion per variable."""

    literals: tuple[str, ...]
    conversions: tuple[str, ...]

    @property
    def template(self) -> str:
        return PLACEHOLDER.join(self.literals)


def _percent_format(message: str, nargs: int) -> Format | None:
    if nargs == 0:
        return None if PERCENT_FIELD.search(message) else Format((message,), ())
    literals = []
    conversions = []
    current = ""
    pos = 0
    for match in PERCENT_FIELD.finditer(message):
        literal = message[pos : match.start()]
        if "%" in literal:
            return None
        current += literal
        pos = match.end()
        conversion = match.group(1)
        if conversion is None:
            current += "%"
            continue
        literals.append(current)
        conversions.append(conversion)
        current = ""
    tail = message[pos:]
    if "%" in tail or len(conversions) != nargs:
        return None
    return Format((*literals, current + tail), tuple(conversions))


def _fstring_format(message: ast.JoinedStr) -> Format | None:
    literals = [""]
    conversions = []
    for part in message.values:
        if isinstance(part, ast.Constant) and isinstance(part.value, str):
            literals[-1] += part.value
            continue
        if not isinstance(part, ast.FormattedValue) or isinstance(part.value, ast.Constant):
            return None
        conversion = "s" if part.conversion == -1 else chr(part.conversion)
        if part.format_spec is not None:
            spec = part.format_spec.values
            if len(spec) != 1 or not isinstance(spec[0], ast.Constant):
                return None
            match = re.fullmatch(r"(?:\.\d+)?([diouxXeEfFgGs])", spec[0].value)
            if match is None or part.conversion != -1:
                return None
            conversion = match.group(1)
        conversions.append(conversion)
        literals.append("")
    return Format(tuple(literals), tuple(conversions))


def _resolve_name(expr: ast.expr) -> str:
    if isinstance(expr, ast.Name):
        return expr.id
    if isinstance(expr, ast.Attribute):
        return f"{_resolve_name(expr.value)}.{expr.attr}"
    return ""


def extract(source: str):
    """Yield supported logging calls without executing the parsed module."""
    root = ast.parse(source)
    nodes = list(ast.walk(root))
    loggers = set()
    functions = set()
    factories = set()
    for node in nodes:
        if isinstance(node, ast.Import):
            loggers.update(name.asname or name.name for name in node.names if name.name == "logging")
        elif isinstance(node, ast.ImportFrom) and node.module == "logging":
            functions.update(name.asname or name.name for name in node.names if name.name in LEVELS)
            factories.update(name.asname or name.name for name in node.names if name.name == "getLogger")
    factories.update(f"{name}.getLogger" for name in loggers)
    for node in nodes:
        if (
            isinstance(node, (ast.Assign, ast.AnnAssign))
            and isinstance(node.value, ast.Call)
            and _resolve_name(node.value.func) in factories
        ):
            targets = node.targets if isinstance(node, ast.Assign) else [node.target]
            loggers.update(
                _resolve_name(target) for target in targets if isinstance(target, (ast.Name, ast.Attribute))
            )
    for node in sorted(
        (node for node in nodes if isinstance(node, ast.Call)), key=lambda node: (node.lineno, node.col_offset)
    ):
        name = _resolve_name(node.func)
        receiver, dot, level = name.rpartition(".")
        if not node.args or not ((dot and receiver in loggers and level in LEVELS) or (not dot and name in functions)):
            continue
        message, *arguments = node.args
        if any(isinstance(argument, (ast.Starred, ast.Constant)) for argument in arguments):
            continue
        if isinstance(message, ast.Constant) and isinstance(message.value, str):
            fmt = _percent_format(message.value, len(arguments))
        elif isinstance(message, ast.JoinedStr) and not arguments:
            fmt = _fstring_format(message)
        else:
            continue
        if (
            fmt is not None
            and 12 <= len(fmt.template) <= 170
            and fmt.template.strip() == fmt.template
            and len(fmt.conversions) <= 5
            and all(part for part in fmt.literals[1:-1])
            and all(character.isprintable() for character in fmt.template)
            and all(PLACEHOLDER not in literal and "<|" not in literal for literal in fmt.literals)
        ):
            yield fmt


def _value(conversion: str, rng: Random, partition: str, literal_hint: str) -> str:
    if conversion == "c":
        return rng.choice("abcdefghijklmnopqrstuvwxyz")
    if conversion in "diuoxX":
        base = conversion if conversion in "oxX" else "d"
        return format(rng.randrange(1, 50000), base)
    if conversion in "eEfFgG":
        return f"{rng.randrange(1, 100)}.{rng.randrange(100):02d}"
    words = WORDS[partition]
    first, second = rng.sample(words, 2)
    if any(word in literal_hint.casefold() for word in ("path", "file", "directory", "writing", "disk")):
        value = f"/tmp/{first}/{second}.log"
    elif any(word in literal_hint.casefold() for word in ("url", "request", "fetch", "http")):
        value = f"https://{first}.example/{second}"
    else:
        value = rng.choice((first, f"{first}-{second}", f"{first} {second}", f"{first}_{rng.randrange(10, 1000)}"))
    return repr(value) if conversion in "ra" else value


def render(fmt: Format, rng: Random, partition: str) -> tuple[str, list[tuple[int, int]]]:
    """Render a synthetic message and return character offsets for runtime values."""
    message = fmt.literals[0]
    spans = []
    for (before, after), conversion in zip(pairwise(fmt.literals), fmt.conversions, strict=True):
        value = _value(conversion, rng, partition, before[-24:] + after[:20])
        spans.append((len(message), len(message) + len(value)))
        message += value + after
    return message, spans


def validate_eval_rows(rows: list[dict]) -> None:
    """Require a single user turn with no target message in the prompt."""
    for index, row in enumerate(rows):
        if row.get("prompt") != [{"role": "user", "content": PROMPT + row["message"]}]:
            raise ValueError(f"Evaluation row {index} must contain exactly one user message.")


def score_template(message: str, output: str, spans) -> tuple[int, int]:
    """Return correctly masked spans and total predicted spans."""
    literals = output.split(PLACEHOLDER)
    pattern = "(.+?)".join(re.escape(part) for part in literals)
    match = re.fullmatch(pattern, message)
    predicted = set() if match is None else {match.span(i) for i in range(1, len(literals))}
    return len(predicted.intersection(map(tuple, spans))), len(literals) - 1


def mask_patterns(message: str) -> str:
    """Mask common scalar and path formats without a learned model."""
    return BASELINE.sub(PLACEHOLDER, message)


def _key(template: str) -> str:
    return " ".join(re.findall(r"[a-z]+|\d+|<\*>", template.casefold()))


def _near_duplicate(candidate: str, previous: list[str]) -> bool:
    for reference in previous:
        if min(len(candidate), len(reference)) < 0.85 * max(len(candidate), len(reference)):
            continue
        if candidate == reference or SequenceMatcher(None, candidate, reference, autojunk=False).ratio() >= 0.88:
            return True
    return False


def _read_projects(manifest: Path) -> list[tuple[str, str, str]]:
    projects = []
    for row in manifest.read_text(encoding="utf-8").splitlines():
        split, repo, license_id, revision = row.split("\t")
        if license_id not in ALLOWED_LICENSES or re.fullmatch(r"[\da-f]{40}", revision) is None:
            raise ValueError(f"Unrecognized license or revision for {repo}.")
        if re.fullmatch(r"[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+", repo) is None or split not in WORDS:
            raise ValueError(f"Unrecognized project or split for {repo}.")
        projects.append((split, repo, revision))
    return projects


def _fetch_sources(sources: Path, manifest: Path) -> None:
    for _, repo, revision in _read_projects(manifest):
        directory = sources / repo.rsplit("/", 1)[1]
        with tempfile.TemporaryDirectory(dir=sources) as temporary:
            staging = Path(temporary)
            archive = staging / "code.tar.gz"
            url = f"https://codeload.github.com/{repo}/tar.gz/{revision}"
            with urllib.request.urlopen(url, timeout=60) as response, archive.open("wb") as output:
                shutil.copyfileobj(response, output)
            with tarfile.open(archive) as source:
                source.extractall(staging, filter="data")
            (extracted,) = (path for path in staging.iterdir() if path.is_dir())
            extracted.rename(directory)


def _sample(rows: list[dict], count: int, rng: Random) -> list[dict]:
    buckets = defaultdict(list)
    for row in rows:
        project = row["source"].split("/", 2)[:2]
        buckets[tuple(project), row["expected"]].append(row)
    keys = list(buckets)
    rng.shuffle(keys)
    queues = defaultdict(deque)
    for key in keys:
        queues[key[0]].append(deque(buckets[key]))
    sampled = []
    while len(sampled) < count and queues:
        for project in list(queues):
            templates = queues[project]
            variants = templates.popleft()
            sampled.append(variants.popleft())
            if variants:
                templates.append(variants)
            if not templates:
                del queues[project]
            if len(sampled) == count:
                break
    if len(sampled) != count:
        raise ValueError(f"Only {len(sampled)} eligible rows for requested sample of {count}.")
    rng.shuffle(sampled)
    return sampled


def build_rows(sources: Path, manifest: Path) -> dict[str, list[dict]]:
    """Create project-separated datasets and exclude near matches across splits."""
    projects = _read_projects(manifest)
    rows = {split: [] for split in WORDS}
    rng = Random(20261206)
    previous_keys = []
    seen_messages = set()
    for split in ("test", "dev", "train"):
        keys = []
        used = set()
        for partition, repo, _ in projects:
            if partition != split:
                continue
            directory = sources / repo.rsplit("/", 1)[1]
            if not directory.is_dir():
                raise FileNotFoundError(directory)
            python_files = sorted(path for path in directory.rglob("*.py") if path.is_file())
            if not python_files:
                raise ValueError(f"{directory} contains no Python source.")
            for path in python_files:
                relative = path.relative_to(directory)
                if SKIP_DIRS.intersection(relative.parts) or path.name.startswith("test_"):
                    continue
                try:
                    templates = list(extract(path.read_text(encoding="utf-8")))
                except (SyntaxError, UnicodeDecodeError):
                    continue
                for fmt in templates:
                    key = _key(fmt.template)
                    if not key or key in used or _near_duplicate(key, previous_keys):
                        continue
                    used.add(key)
                    keys.append(key)
                    count = (10 if split == "train" else 2) if fmt.conversions else 1
                    for _ in range(count):
                        message, spans = render(fmt, rng, split)
                        if message in seen_messages or score_template(message, fmt.template, spans) != (
                            len(spans),
                            len(spans),
                        ):
                            continue
                        seen_messages.add(message)
                        prompt = [{"role": "user", "content": PROMPT + message}]
                        row = {
                            "prompt": prompt,
                            "reasoning": "none",
                            "source": repo + "/" + relative.as_posix(),
                            "message": message,
                            "expected": fmt.template,
                            "spans": spans,
                        }
                        if split == "train":
                            prompt.append({"role": "assistant", "content": fmt.template})
                        rows[split].append(row)
        previous_keys.extend(keys)
        rows[split] = _sample(rows[split], ROW_COUNTS[split], rng)
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sources", type=Path)
    parser.add_argument("--manifest", type=Path, default=Path(__file__).with_name("sources.tsv"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.sources is None:
        with tempfile.TemporaryDirectory() as directory:
            _fetch_sources(Path(directory), args.manifest)
            rows = build_rows(Path(directory), args.manifest)
    else:
        rows = build_rows(args.sources, args.manifest)
    args.output.mkdir(parents=True, exist_ok=True)
    for split, cases in rows.items():
        with (args.output / f"{split}.jsonl").open("x", encoding="utf-8") as output:
            for case in cases:
                output.write(json.dumps(case) + "\n")
        summary = {"split": split, "rows": len(cases), "templates": len({case["expected"] for case in cases})}
        print(json.dumps(summary))  # noqa: T201


if __name__ == "__main__":
    main()
