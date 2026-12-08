"""รายการงานค้างของโปรเจกต์ (helper)

เก็บใน TODO.json (แก้ด้วยคำสั่งข้างล่าง) และสร้าง TODO.md ให้อ่านทุกครั้งที่เปลี่ยน
สถานะ: todo / doing / blocked / done
หมวด: method (จุดอ่อนของวิธี), evidence (หลักฐานยังไม่พอ), course (เรื่องวิชา), infra (โค้ด / การทำซ้ำ)
needs: none / gpu / download / llm / user (อะไรที่ต้องมีก่อนทำได้ — download / user ต้องขออนุญาตผู้ใช้ก่อน)

ใช้ (python ตัวไหนก็ได้, ไม่มี dependency):
  python tools/todo.py                         แสดงรายการที่ยังไม่เสร็จ (เรียงตาม priority)
  python tools/todo.py all                     แสดงทั้งหมดรวมที่เสร็จแล้ว
  python tools/todo.py add "ชื่องาน" --cat method --pri 1 --needs gpu --ref R48 --why "เหตุผล"
  python tools/todo.py start 3                 เริ่มทำ
  python tools/todo.py note 3 "ข้อความ"        บันทึกความคืบหน้า
  python tools/todo.py block 3 "รออะไร"        ติด
  python tools/todo.py done 3 "ผลที่ได้ [R50]" เสร็จ (ใส่ผลสั้นๆ และหัวข้อที่บันทึก)
  python tools/todo.py show 3                  ดูรายละเอียด
  python tools/todo.py md                      สร้าง TODO.md ใหม่
"""
from __future__ import annotations
import sys as _sys  # noqa: E402
from pathlib import Path as _Path  # noqa: E402
_ROOT = _Path(__file__).resolve().parents[1]  # std_rag_bench/ (tools/); import ข้ามโฟลเดอร์ใน exp/ และ tools/ ได้
_sys.path[:0] = [str(_d) for _d in sorted((_ROOT / "exp").iterdir()) if _d.is_dir()] + [str(_ROOT / "tools")]

import datetime as dt
import json
import sys
from pathlib import Path

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")
HERE = Path(__file__).resolve().parents[1]
DB, MD = HERE / "TODO.json", HERE / "TODO.md"
STATUS = ["doing", "todo", "blocked", "done"]
MARK = {"todo": "☐", "doing": "▶", "blocked": "⛔", "done": "✔"}
CATS = {"method": "จุดอ่อนของวิธี", "evidence": "หลักฐานยังไม่พอ", "course": "เรื่องวิชา", "infra": "โค้ด / การทำซ้ำ"}


def now():
    return dt.datetime.now().strftime("%Y-%m-%d %H:%M")


def load():
    return json.loads(DB.read_text(encoding="utf-8")) if DB.exists() else {"next_id": 1, "items": []}


def save(db):
    DB.write_text(json.dumps(db, indent=1, ensure_ascii=False), encoding="utf-8")
    write_md(db)


def get(db, i):
    for it in db["items"]:
        if it["id"] == int(i):
            return it
    sys.exit(f"ไม่มีงาน #{i}")


def order(items):
    return sorted(items, key=lambda it: (STATUS.index(it["status"]), it["pri"], it["id"]))


def line(it):
    tags = " ".join(x for x in (f"[{it['cat']}]", f"P{it['pri']}", f"needs:{it['needs']}" if it["needs"] != "none" else "", it["ref"]) if x)
    return f"{MARK[it['status']]} #{it['id']:<3d} {it['title']}  {tags}"


def write_md(db):
    L = ["# งานค้าง", "", f"*สร้างจาก `TODO.json` ด้วย `todo.py` — อย่าแก้มือ (อัปเดต {now()})*", "",
         "สถานะ: ▶ กำลังทำ · ☐ ยังไม่ทำ · ⛔ ติด · ✔ เสร็จ — P1 สำคัญสุด; needs = สิ่งที่ต้องมีก่อน (download / user ต้องขออนุญาตก่อน)", ""]
    for cat, name in CATS.items():
        its = [it for it in order(db["items"]) if it["cat"] == cat and it["status"] != "done"]
        if not its:
            continue
        L += [f"## {name}", "", "| | # | งาน | P | needs | อ้างอิง | ทำไม / สถานะล่าสุด |", "|---|---|---|---|---|---|---|"]
        for it in its:
            last = it["log"][-1]["text"] if it["log"] else it["why"]
            L.append(f"| {MARK[it['status']]} | {it['id']} | {it['title']} | {it['pri']} | {it['needs']} | {it['ref']} | {last.replace('|', '/')} |")
        L.append("")
    done = [it for it in order(db["items"]) if it["status"] == "done"]
    if done:
        L += ["## เสร็จแล้ว", "", "| # | งาน | ผล | เสร็จเมื่อ |", "|---|---|---|---|"]
        for it in sorted(done, key=lambda x: x["updated"], reverse=True):
            L.append(f"| {it['id']} | {it['title']} | {(it['result'] or '').replace('|', '/')} | {it['updated']} |")
        L.append("")
    MD.write_text("\n".join(L), encoding="utf-8")


def opt(args, name, default):
    if name in args:
        i = args.index(name)
        v = args[i + 1]
        del args[i:i + 2]
        return v
    return default


def main(argv):
    db = load()
    cmd = argv[0] if argv else "list"
    a = argv[1:]
    if cmd in ("list", "all"):
        for it in order(db["items"]):
            if cmd == "all" or it["status"] != "done":
                print(line(it))
        return
    if cmd == "md":
        write_md(db); print(f"เขียน {MD.name}"); return
    if cmd == "add":
        cat, pri = opt(a, "--cat", "method"), int(opt(a, "--pri", "2"))
        needs, ref, why = opt(a, "--needs", "none"), opt(a, "--ref", ""), opt(a, "--why", "")
        assert cat in CATS, f"หมวดต้องเป็น {list(CATS)}"
        it = {"id": db["next_id"], "title": " ".join(a), "cat": cat, "pri": pri, "needs": needs, "ref": ref, "why": why,
              "status": "todo", "result": "", "log": [], "created": now(), "updated": now()}
        db["items"].append(it); db["next_id"] += 1
        save(db); print(line(it)); return
    if cmd == "show":
        it = get(db, a[0])
        print(line(it)); print(f"   ทำไม: {it['why']}")
        for e in it["log"]:
            print(f"   {e['t']}  {e['text']}")
        if it["result"]:
            print(f"   ผล: {it['result']}")
        return
    it = get(db, a[0]); text = " ".join(a[1:])
    if cmd == "start":
        it["status"] = "doing"; text = text or "เริ่มทำ"
    elif cmd == "block":
        it["status"] = "blocked"
    elif cmd == "done":
        it["status"] = "done"; it["result"] = text
    elif cmd == "reopen":
        it["status"] = "todo"
    elif cmd != "note":
        sys.exit(__doc__)
    if text:
        it["log"].append({"t": now(), "text": text})
    it["updated"] = now()
    save(db); print(line(it))


if __name__ == "__main__":
    main(sys.argv[1:])
