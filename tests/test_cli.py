import pytest

from aice.cli import build_parser, main


def test_parser_subcommands():
    parser = build_parser()
    args = parser.parse_args(["train", "--env", "tmaze", "--seed", "1"])
    assert args.command == "train"
    args = parser.parse_args(["generate-synthetic", "--env", "orbital", "--n", "2"])
    assert args.n == 2


def test_generate_synthetic_cli(tmp_path):
    pytest.importorskip("torch")
    out = tmp_path / "s.jsonl"
    rc = main(
        [
            "generate-synthetic",
            "--env",
            "tmaze",
            "--n",
            "2",
            "--seed",
            "0",
            "--out",
            str(out),
        ]
    )
    assert rc == 0
    assert out.exists()
    assert len(out.read_text().strip().splitlines()) == 2
