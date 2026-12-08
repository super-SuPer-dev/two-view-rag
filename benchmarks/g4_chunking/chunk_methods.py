"""วิธีตัด chunk แบบไม่ใช้ LLM (ใช้ร่วมกับ chunk_robust.py) — ทุกตัวคืนช่วงตัวอักษร [a, b) บนข้อความเอกสาร

ตัวตั้ง: orig (ของชุดข้อมูล)
กฎ: fixed (token), fixed แบบซ้อน, กลุ่มประโยค, ย่อหน้า, recursive, struct (รวมหัวข้อกับเนื้อหา แบบกฎข้อ 1 ของ heading_merge ซึ่งเป็นการทดลองสำรวจ)
ความหมาย: semantic เกณฑ์คงที่ / ปรับตามเอกสาร (embedding ของประโยค), TextTiling (คำศัพท์, Hearst 1997)
หน่วยประโยค: อังกฤษตัดหลัง . ! ? หรือขึ้นบรรทัด; ไทยตัดที่ขึ้นบรรทัด แล้วตัดที่เว้นวรรคเมื่อสะสมได้ ≥ 80 ตัวอักษร
(pythainlp sent_tokenize ต้องใช้ pycrfsuite ซึ่งไม่ได้ติดตั้ง จึงใช้กฎนี้)
"""
from __future__ import annotations

import bisect
import math
import re
from collections import Counter

import numpy as np

CAP = 512  # token สูงสุดต่อ chunk ของวิธีที่ขนาดไม่คงที่


class Doc:
    def __init__(self, text, offsets, thai):
        self.text, self.off, self.thai = text, offsets, thai
        self.starts = [a for a, _ in offsets]

    def ntok(self, a, b):
        return bisect.bisect_left(self.starts, b) - bisect.bisect_left(self.starts, a)


def strip_span(d, a, b):
    s = d.text[a:b]
    l = len(s) - len(s.lstrip())
    r = len(s) - len(s.rstrip())
    return (a + l, b - r) if b - r > a + l else None


def clean(d, spans):
    return [x for x in (strip_span(d, a, b) for a, b in spans) if x]


def by_tokens(d, n, stride=None, a=0, b=None):
    b = len(d.text) if b is None else b
    i0, i1 = bisect.bisect_left(d.starts, a), bisect.bisect_left(d.starts, b)
    stride = stride or n
    out, i = [], i0
    while i < i1:
        j = min(i + n, i1)
        # ขอบ chunk = จุดเริ่มของ token ถัดไป (ตัวอักษรที่ tokenizer ข้ามไปจึงไม่ตกหล่น); ตัวแรก / ตัวสุดท้ายชนขอบช่วง
        out.append((a if i == i0 else d.off[i][0], d.off[j][0] if j < i1 else b))
        if j == i1:
            break
        i += stride
    return out or [(a, b)]


def cut(d, pattern, a, b):
    """แบ่ง [a, b) ที่ตัวคั่น (ตัวคั่นติดไปกับท่อนหน้า)"""
    out, s = [], a
    for m in re.finditer(pattern, d.text[a:b]):
        e = a + m.end()
        if e > s:
            out.append((s, e)); s = e
    if s < b:
        out.append((s, b))
    return out


def sentences(d):
    if not d.thai:
        units = cut(d, r"(?<=[.!?])\s+|\n+", 0, len(d.text))
    else:
        units = []
        for a, b in cut(d, r"\n+", 0, len(d.text)):
            s = a
            for m in re.finditer(r" +", d.text[a:b]):
                e = a + m.end()
                if e - s >= 80:
                    units.append((s, e)); s = e
            if s < b:
                units.append((s, b))
    out = []
    for a, b in clean(d, units):
        out += clean(d, by_tokens(d, CAP, a=a, b=b)) if d.ntok(a, b) > CAP else [(a, b)]
    return out


def pack(d, units, limit, breaks=()):
    """รวมหน่วยที่ติดกันจนเกิน limit token หรือเจอจุดตัด (ดัชนีหน่วยที่เริ่ม chunk ใหม่)"""
    out, cur = [], None
    for i, (a, b) in enumerate(units):
        if cur is not None and (i in breaks or d.ntok(cur[0], b) > limit):
            out.append(cur); cur = None
        cur = (a, b) if cur is None else (cur[0], b)
    if cur is not None:
        out.append(cur)
    return out


def group(d, k):
    u = sentences(d)
    out = []
    for i in range(0, len(u), k):
        a, b = u[i][0], u[min(i + k, len(u)) - 1][1]
        out += clean(d, by_tokens(d, CAP, a=a, b=b)) if d.ntok(a, b) > CAP else [(a, b)]
    return out


def paragraphs(d):
    out = []
    for a, b in clean(d, cut(d, r"\n+", 0, len(d.text))):
        out += clean(d, by_tokens(d, CAP, a=a, b=b)) if d.ntok(a, b) > CAP else [(a, b)]
    return out


def recursive(d, limit):
    seps = [r"\n\s*\n", r"\n", r"(?<=[.!?])\s+", r" +"]

    def split(a, b, k):
        if d.ntok(a, b) <= limit:
            return [(a, b)]
        if k == len(seps):
            return by_tokens(d, limit, a=a, b=b)
        parts = cut(d, seps[k], a, b)
        if len(parts) == 1:
            return split(a, b, k + 1)
        return [x for p in parts for x in split(p[0], p[1], k + 1)]
    return pack(d, clean(d, split(0, len(d.text), 0)), limit)


def semantic(d, units, emb_units, mode, value):
    """mode 'fixed': ตัดเมื่อ cosine ของประโยคติดกัน < value; 'adaptive': ตัดเมื่อระยะ (1 − cos) > percentile value ของเอกสาร"""
    if len(units) < 2:
        return list(units)
    sim = (emb_units[:-1] * emb_units[1:]).sum(1)
    br = (sim < value) if mode == "fixed" else ((1 - sim) > np.percentile(1 - sim, value))
    return pack(d, units, CAP, set((np.where(br)[0] + 1).tolist()))


def terms(d, a, b):
    s = d.text[a:b].lower()
    if d.thai:
        s = re.sub(r"\s+", "", s)
        return Counter(s[i:i + 3] for i in range(max(0, len(s) - 2)))
    return Counter(re.findall(r"[a-z0-9]+", s))


def texttiling(d, units, k=3):
    """Hearst: cosine ของถุงคำ k หน่วยซ้าย / ขวาที่ทุกรอยต่อ → depth score; ตัดเมื่อ depth > mean − std / 2"""
    if len(units) < 2:
        return list(units)
    bags = [terms(d, a, b) for a, b in units]
    sim = []
    for g in range(1, len(units)):
        L, R = sum(bags[max(0, g - k):g], Counter()), sum(bags[g:g + k], Counter())
        num = sum(v * R[t] for t, v in L.items())
        den = math.sqrt(sum(v * v for v in L.values()) * sum(v * v for v in R.values()))
        sim.append(num / den if den else 0.0)
    depth = []
    for i, s in enumerate(sim):
        lp = i
        while lp > 0 and sim[lp - 1] >= sim[lp]:
            lp -= 1
        rp = i
        while rp < len(sim) - 1 and sim[rp + 1] >= sim[rp]:
            rp += 1
        depth.append(sim[lp] - s + sim[rp] - s)
    depth = np.array(depth)
    thr = depth.mean() - depth.std() / 2
    peaks = {i + 1 for i in range(len(depth)) if depth[i] > thr and depth[i] > 0
             and (i == 0 or sim[i] <= sim[i - 1]) and (i == len(sim) - 1 or sim[i] <= sim[i + 1])}
    return pack(d, units, CAP, peaks)


def is_head(c):
    c = c.strip()
    return c == "" or (c.endswith(":") and len(c) <= 80)


def struct(d, orig):
    """รวมหัวข้อ / ท่อนว่างกับท่อนเนื้อหาถัดไป (กฎข้อ 1 ของ heading_merge)"""
    out, start, held = [], None, False
    for a, b in orig:
        if is_head(d.text[a:b]):
            start, held = (a if start is None else start), True
            continue
        out.append((a if start is None else start, b)); start, held = None, False
    if held:
        if out:
            out[-1] = (out[-1][0], orig[-1][1])
        else:
            out = [(start, orig[-1][1])]
    return out


RULE_CONFIGS = ("fix64", "fix128", "fix256", "fix512", "over128", "over256", "sent3", "sent5", "para", "rec256", "struct", "tiling")
SEM_CONFIGS = ("sem-fixed", "sem-adapt")


def make(d, name, orig, emb_units=None):
    if name == "orig":
        return list(orig)
    if name.startswith("fix"):
        return clean(d, by_tokens(d, int(name[3:])))
    if name.startswith("over"):
        n = int(name[4:])
        return clean(d, by_tokens(d, n, stride=n * 3 // 4))
    if name.startswith("sent"):
        return group(d, int(name[4:]))
    if name == "para":
        return paragraphs(d)
    if name == "rec256":
        return recursive(d, 256)
    if name == "struct":
        return struct(d, orig)
    if name == "tiling":
        return texttiling(d, sentences(d))
    units = sentences(d)
    mode, value = ("fixed", 0.5) if name == "sem-fixed" else ("adaptive", 75)
    return semantic(d, units, emb_units, mode, value)


def covered_all(d, spans):
    """ตัวอักษรที่ไม่ใช่ช่องว่างซึ่งไม่อยู่ใน chunk ใดเลย (ต้องเป็น 0 สำหรับวิธีที่สร้างใหม่)"""
    mask = np.zeros(len(d.text), bool)
    for a, b in spans:
        mask[a:b] = True
    return sum(1 for i in np.where(~mask)[0] if not d.text[i].isspace())
