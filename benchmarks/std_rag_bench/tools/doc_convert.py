"""แปลงตัวเลขที่พิมพ์มือในต้นฉบับเป็นคำสั่ง {{v}} / {{calc}} ทีละตัว — เขียนเฉพาะเมื่อผลที่ render ตรงกับข้อความเดิมทุกตัวอักษร

ใช้เมื่อ docs.py link ผูกเองไม่ได้ (ตัวเลขในข้อความ, ค่าเฉลี่ย, ส่วนต่าง): เขียนไฟล์ spec แล้วรัน
  .venv/Scripts/python.exe tools/doc_convert.py <spec.txt> [--apply]
spec: หนึ่งบรรทัดต่อตัวเลข, คั่นด้วย ' ;; '
  <ไฟล์ใน docs_src> ;; <ข้อความรอบตัวเลขที่มี ⟦ตัวเลข⟧ หนึ่งตัว และหาเจอครั้งเดียวในไฟล์> ;; <คำสั่ง เช่น v std_pipeline.json :: A|covid-qa :: STD :: nDCG@10 | .1f>
  บรรทัดว่าง / ขึ้นต้นด้วย # = ข้าม
ตัวที่ render ไม่ตรง (เช่น ปัดต่าง) จะแสดงทั้งสองค่าแล้วไม่เขียน — ถ้าค่าจาก JSON ถูกกว่า ใส่ ! ท้ายบรรทัด spec เพื่อยอมรับค่าใหม่
"""
from __future__ import annotations

import sys as _sys  # noqa: E402
from pathlib import Path as _Path  # noqa: E402
_ROOT = _Path(__file__).resolve().parents[1]  # std_rag_bench/ (tools/)
_sys.path[:0] = [str(_d) for _d in sorted((_ROOT / "exp").iterdir()) if _d.is_dir()] + [str(_ROOT / "tools")]

import re  # noqa: E402
import sys  # noqa: E402

import docs  # noqa: E402

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")


def main(spec_path, apply):
    orig, edits, ok, bad = {}, {}, 0, 0  # หาตำแหน่งในข้อความเดิมทั้งหมดก่อน แล้วแทนทีเดียว (ตัวเลขหลายตัวในวลีเดียวกันได้)
    for n, line in enumerate(open(spec_path, encoding="utf-8"), 1):
        line = line.rstrip("\n")
        if not line.strip() or line.startswith("#"):
            continue
        force = line.endswith(" !")
        f, ctx, cmd = [x.strip() for x in line.rstrip(" !").split(" ;; ")]
        p = docs.SRC / f
        t = orig.setdefault(p, p.read_text(encoding="utf-8"))
        m = re.search(r"⟦(.*?)⟧", ctx)
        tok = m.group(1)
        before = ctx.replace("⟦", "").replace("⟧", "")
        if t.count(before) != 1:
            print(f"  ✗ บรรทัด {n}: ข้อความรอบตัวเลขพบ {t.count(before)} ครั้ง (ต้อง 1): {before[:60]}")
            bad += 1
            continue
        kind, _, arg = cmd.partition(" ")
        try:
            got = docs.directive(kind, arg, f"spec:{n}")
        except ValueError as e:
            print(f"  ✗ บรรทัด {n}: {e}")
            bad += 1
            continue
        if got != tok and not force:
            print(f"  ✗ บรรทัด {n}: ได้ {got!r} แต่ข้อความเดิม {tok!r} — {before[:60]}")
            bad += 1
            continue
        start = t.index(before) + m.start()
        edits.setdefault(p, []).append((start, start + len(tok), "{{" + cmd + "}}"))
        ok += 1
        if got != tok:
            print(f"  ! บรรทัด {n}: เปลี่ยน {tok} → {got} (ยอมรับค่าจาก JSON)")
    print(f"  แปลงได้ {ok}, ไม่ผ่าน {bad}")
    if apply:
        for p, es in edits.items():
            t = orig[p]
            last = None
            for a, b, d in sorted(set(es), reverse=True):
                assert last is None or b <= last, f"ตำแหน่งซ้อนกันใน {p.name}"
                t, last = t[:a] + d + t[b:], a
            p.write_text(t, encoding="utf-8")
        print(f"  เขียน {len(edits)} ไฟล์ — รัน docs.py build ต่อ")


if __name__ == "__main__":
    main(sys.argv[1], "--apply" in sys.argv)
