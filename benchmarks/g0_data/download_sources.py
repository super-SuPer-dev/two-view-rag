"""ดาวน์โหลดไฟล์ข้อมูลต้นทาง 5 ไฟล์ที่สคริปต์อื่นต้องใช้ (Qasper test / validation, NitiBench, WangchanX)

ทุกไฟล์ตรึง revision (commit) ของ Hugging Face ไว้ ได้ไฟล์เดิมทุกไบต์แม้ repo ต้นทางจะอัปเดตภายหลัง
และตรวจ SHA-256 กับ data_manifest.txt ก่อนเขียนลง data/ (ไฟล์ที่มีอยู่และ hash ตรงแล้วจะข้าม)

ใช้: python benchmarks/run_experiments.py script download_sources
"""
from __future__ import annotations

import hashlib
import shutil
import sys
from pathlib import Path

from huggingface_hub import hf_hub_download

from benchmarks.common.paths import DATA_DIR

sys.stdout.reconfigure(encoding="utf-8")

# ชื่อไฟล์ใน data/ -> (repo, revision ที่ตรึงไว้, path ใน repo)
SOURCES = {
    "qasper_test.parquet": (
        "allenai/qasper", "06806e4608976fc2fac0a090ac425d5b2b29caf4", "qasper/test/0000.parquet"),
    "qasper_validation.parquet": (  # ใช้ใน g7_sota_gate/frag_repro.py
        "allenai/qasper", "06806e4608976fc2fac0a090ac425d5b2b29caf4", "qasper/validation/0000.parquet"),
    "nitibench_ccl.parquet": (
        "VISAI-AI/nitibench", "9f75697075e0f5691e3b821037b908c05f1821a7", "data/ccl-00000-of-00001.parquet"),
    "nitibench_statute.parquet": (
        "VISAI-AI/nitibench-statute", "069e774f015a50e801dbe2055a29be580c54a83c", "data/ccl-00000-of-00001.parquet"),
    "wangchanx_train.parquet": (
        "airesearch/WangchanX-Legal-ThaiCCL-RAG", "654e1a10afc44ecaee36fd739bc90078dcc62388",
        "data/train-00000-of-00001.parquet"),
}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def expected_hashes() -> dict[str, str]:
    lines = Path(__file__).with_name("data_manifest.txt").read_text(encoding="utf-8").splitlines()
    return {parts[2]: parts[0] for parts in (line.split() for line in lines) if len(parts) == 3}


def main() -> None:
    expected = expected_hashes()
    for name, (repo, revision, path_in_repo) in SOURCES.items():
        target = DATA_DIR / name
        if target.exists() and sha256(target) == expected[name]:
            print(f"  มีแล้ว   {name}")
            continue
        cached = Path(hf_hub_download(repo, path_in_repo, repo_type="dataset", revision=revision))
        if sha256(cached) != expected[name]:
            sys.exit(f"SHA-256 ของ {repo}/{path_in_repo} ไม่ตรงกับ data_manifest.txt")
        shutil.copyfile(cached, target)
        print(f"  ดาวน์โหลด {name}  <- {repo}@{revision[:8]}")
    print(f"ไฟล์ต้นทางครบ {len(SOURCES)} ไฟล์ใน {DATA_DIR}")


if __name__ == "__main__":
    main()
