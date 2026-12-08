"""checksum ของไฟล์ใน data/ (ซึ่งไม่อยู่ใน git) — ใช้ยืนยันว่าข้อมูลบนเครื่องตรงกับที่ใช้ทำผลในรายงาน

ใช้:  python benchmarks/run_experiments.py script data_manifest        เขียน data_manifest.txt ใหม่ (sha256, ขนาด, ชื่อไฟล์)
      python benchmarks/run_experiments.py script data_manifest check  ตรวจไฟล์ใน data/ กับ data_manifest.txt
"""
import hashlib
import sys
from pathlib import Path

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")
from benchmarks.common.paths import DATA_DIR
DATA, MAN = DATA_DIR, Path(__file__).with_name("data_manifest.txt")


def sha(p):
    h = hashlib.sha256()
    with p.open("rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def scan():
    return {p.relative_to(DATA).as_posix(): (sha(p), p.stat().st_size) for p in sorted(DATA.rglob("*")) if p.is_file()}


def main():
    if len(sys.argv) > 1 and sys.argv[1] == "check":
        want = {}
        for line in MAN.read_text(encoding="utf-8").splitlines():
            if line and not line.startswith("#"):
                h, n, name = line.split(None, 2)
                want[name] = (h, int(n))
        have = scan()
        bad = [n for n in want if have.get(n) != want[n]]
        extra = [n for n in have if n not in want]
        for n in bad:
            print(f"  ต่าง / หาย: {n}")
        for n in extra:
            print(f"  ไม่อยู่ใน manifest: {n}")
        print(f"  ตรง {len(want) - len(bad)} / {len(want)} ไฟล์")
        sys.exit(1 if bad else 0)
    have = scan()
    MAN.write_text("# sha256  ขนาด(ไบต์)  ไฟล์ใน data/ — สร้างด้วย data_manifest.py\n"
                   + "".join(f"{h} {n} {name}\n" for name, (h, n) in have.items()), encoding="utf-8")
    print(f"  {len(have)} ไฟล์ → {MAN.name}")


if __name__ == "__main__":
    main()
