"""ตัวเลขจาก paper (arXiv:2409.04701v3) ไว้เทียบกับผลที่เราได้"""

# Table 1: (Sim. Naive, Sim. Late)
TABLE1 = [(0.8486, 0.8495), (0.7084, 0.8249), (0.7535, 0.8498)]

# Table 2: nDCG@10 [%] -> TABLE2[chunker][dataset][model] = (naive, late)
TABLE2 = {
    "fixed": {
        "SciFact": {"J2s": (64.2, 66.1), "J3": (71.8, 73.2), "Nom": (70.7, 70.6)},
        "NFCorpus": {"J2s": (23.5, 30.0), "J3": (35.6, 36.7), "Nom": (35.3, 35.3)},
        "FiQA": {"J2s": (33.3, 33.8), "J3": (46.3, 47.6), "Nom": (37.0, 38.3)},
        "TRECCOVID": {"J2s": (63.4, 64.7), "J3": (73.0, 77.2), "Nom": (72.9, 75.0)},
    },
    "sentences": {
        "SciFact": {"J2s": (64.7, 65.2), "J3": (71.4, 73.2), "Nom": (71.3, 71.4)},
        "NFCorpus": {"J2s": (28.3, 30.0), "J3": (35.8, 36.6), "Nom": (34.7, 35.5)},
        "FiQA": {"J2s": (30.4, 33.9), "J3": (43.7, 48.0), "Nom": (35.1, 37.7)},
        "TRECCOVID": {"J2s": (66.5, 66.6), "J3": (72.4, 76.5), "Nom": (74.2, 76.8)},
    },
    "semantic": {
        "SciFact": {"J2s": (64.3, 65.0), "J3": (71.2, 72.4), "Nom": (70.4, 70.5)},
        "NFCorpus": {"J2s": (27.4, 29.3), "J3": (36.1, 36.6), "Nom": (35.3, 35.3)},
        "FiQA": {"J2s": (30.3, 33.7), "J3": (44.0, 47.6), "Nom": (34.8, 36.9)},
        "TRECCOVID": {"J2s": (66.2, 66.3), "J3": (74.7, 76.2), "Nom": (74.3, 76.1)},
    },
}
TABLE2_AVG = {"fixed": (52.2, 54.0), "sentences": (52.4, 54.3), "semantic": (52.4, 53.8)}
# ข้อความใน Section 4.1: relative improvement เฉลี่ย
TABLE2_REL = {"sentences": 3.63, "fixed": 3.46, "semantic": 2.70}

# Table 4: ต่อ chunk (late, contextual, naive)
TABLE4 = [
    (0.8305, 0.8069, 0.8505),
    (0.8516, 0.8590, 0.6343),
    (0.8424, 0.8546, 0.6169),
    (0.7997, 0.8234, 0.5191),
    (0.8022, 0.8061, 0.6007),
]

# Table 5: (max length, chunk size, chunking?) -> nDCG@10
TABLE5_ROWS = [(192, 192, False), (8192, 8192, False), (8192, 128, True), (8192, 512, True)]
TABLE5 = {
    "NarrativeQA": [20.26, 32.73, 46.28, 47.63],
    "2WikiMultiHopQA": [48.86, 70.32, 91.36, 86.3],
    "SummScreenFD": [52.89, 91.24, 88.21, 89.71],
    "QMSum": [14.45, 36.81, 47.99, 48.34],
}

# Table 6: dataset -> (naive w/ overlap, naive w/o, late w/ overlap, late w/o)
TABLE6 = {
    "SciFact": (64.2, 61.7, 66.1, 65.9),
    "NFCorpus": (23.5, 22.8, 30.0, 30.5),
    "FiQA": (33.3, 32.8, 33.8, 34.0),
    "TRECCOVID": (63.4, 64.5, 64.7, 64.9),
}
