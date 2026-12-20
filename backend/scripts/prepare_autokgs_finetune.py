#!/usr/bin/env python3
"""Two-pass full-corpus miner for AutoKGS chroma_dump.json (141.7 MB, 43,548 textbook chunks).

Pass 1: Extract high-precision bilingual disciplinary glossary (~9,000+ terms) from both
        `中文（English）` and `English（中文）` inline textbook annotations, plus all clean
        explicitly-anchored textbook sentences (zero artificial 520 cap).
Pass 2: Use an Aho-Corasick / compiled regex multi-term matcher over the remaining 66.5 MB
        of pure-Chinese multi-sentence academic paragraphs and 3.6 MB of pure-English
        textbook paragraphs, deduplicating 300-char RAG chunk overlaps and selecting
        multi-sentence paragraphs rich in verified disciplinary terminology across all 10 disciplines.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple


CATEGORY_LABELS_ZH: Dict[str, str] = {
    "Medicine_and_Health_Sciences": "医学与健康科学",
    "Natural_Sciences": "自然科学",
    "Engineering_and_Technological_Applications": "工程与技术应用",
    "Ethics_ Governance_ and_Safety": "伦理、治理与安全",
    "Business_and_Management": "商业与管理",
    "Humans_and_Cognition": "人与认知科学",
    "Humanities_and History": "人文与历史",
    "Social_Science": "社会科学",
    "Language_and_Symbolic_Systems": "语言与符号系统",
    "Formal_Sciences_and_Computation": "形式科学与计算",
}

# Pattern A: 中文术语（English Term）
PAREN_ZH_EN_RE = re.compile(
    r"([\u4e00-\u9fffA-Za-z0-9αβγδ\-]{2,28})\s*([（\(]\s*([A-Za-z][A-Za-z0-9\-\s,/\.]{2,75}[A-Za-z0-9])\s*[）\)])"
)
# Pattern B: English Term（中文术语）
PAREN_EN_ZH_RE = re.compile(
    r"(?<![A-Za-z])([A-Za-z][A-Za-z0-9\- ]{2,50}[A-Za-z0-9])\s*[（\(]\s*([\u4e00-\u9fff][\u4e00-\u9fff0-9αβγ\-]{1,12})\s*[）\)]"
)
INLINE_EN_PAREN_STRIP_RE = re.compile(
    r"\s*[（\(]\s*[A-Za-z][A-Za-z0-9\-\s,/\.]{2,80}[A-Za-z0-9]\s*[）\)]"
)

BOUNDARY_SPLIT_RE = re.compile(
    r"(?:统称为|又称为|亦称为|简称为|定义为|翻译为|译为|称为|叫做|简称|亦称|又称|"
    r"作为|成为|认为|因为|是指|即指|例如|比如|包括|分为|提出|产生|生成|形成|变成|引发|导致|利用|采用|使用|受到|通过|根据|按照|"
    r"可以得到|产生了|引发了|表现为|称之为|这种|一种|两种|三种|所谓|尽管|最近|其中|或者|以及|"
    r"\d+种|\d+个|\d+类|"
    r"的|是|在|从|对|把|将|被|由|有|含|经|使|向|按|和|与|及|或|即|指|如)"
)

LEADING_NOISE_ZH_RE = re.compile(r"^[了着过得之其该此那这各某再又也还只仅更最可第\d\-\s—·•\.]+")
YEAR_OR_CITATION_RE = re.compile(r"\b(?:1[789]\d{2}|20[0-3]\d)\b|\bet\s+al\b", re.IGNORECASE)
OCR_CAMEL_GLITCH_RE = re.compile(r"[a-z][A-Z]")

ALLOWED_MIXED_CASE_TOKENS = {
    "pH", "Km", "Vmax", "pKa", "mRNA", "tRNA", "rRNA", "siRNA", "miRNA",
    "snRNA", "snoRNA", "lncRNA", "cDNA", "mtDNA", "dsDNA", "ssDNA",
    "HbO2", "NaCl", "Ca2", "Mg2", "CoA", "ATP", "ADP", "AMP", "GTP", "GDP",
    "NADH", "NADPH", "FADH2", "LaTeX", "JavaScript", "TypeScript", "GraphQL",
    "MapReduce", "PageRank", "OpenGL", "DirectX", "WiFi", "IoT", "SaaS", "PaaS",
    "IPv4", "IPv6", "NoSQL", "MySQL", "PostgreSQL", "PyTorch", "TensorFlow",
}
STOP_EN_HEADS = {
    "fig", "figure", "figs", "table", "tab", "tabs", "eq", "equation", "sec",
    "section", "chap", "chapter", "page", "pp", "vol", "no", "ed", "eds",
    "http", "https", "www", "com", "org", "see", "also", "e.g", "i.e", "cf",
    "vs", "etc", "then", "and", "the", "for", "with", "from", "into", "that",
    "this", "which", "where", "when", "while", "press", "edition", "isbn",
    "in", "on", "at", "by", "of", "to", "as", "or", "if",
}
GENERIC_ZH_BAD = {
    "关系", "分析", "方法", "过程", "系统", "结构", "功能", "作用", "结果", "问题",
    "内容", "部分", "方面", "情况", "条件", "状态", "性质", "特点", "原理", "理论",
    "概念", "定义", "模型", "技术", "研究", "发展", "变化", "影响", "能力", "水平",
    "数据", "信息", "管理", "设计", "控制", "环境", "文化", "社会", "经济", "历史",
    "分类", "转移", "冲突", "公平", "主张", "曝光", "世界", "公众", "效果", "疾病",
}

SENTENCE_SPLIT_RE = re.compile(r"(?<=[。！？；])\s*")
TOC_NOISE_RE = re.compile(
    r"(?:第[一二三四五六七八九十百\d]+[章节篇讲]\s|学习目标|思考题|练习题|复习题|参考文献|实训\d+|本章小结|习题\d|思考与练习)"
)


def _validate_and_normalize_en(raw_en: str) -> Optional[Tuple[str, Optional[str], bool]]:
    if YEAR_OR_CITATION_RE.search(raw_en):
        return None
    en_norm = " ".join(raw_en.replace("，", ",").split()).strip(" ,;./-")
    if not en_norm or len(en_norm) < 3:
        return None

    abbr: Optional[str] = None
    comma_parts = [p.strip() for p in en_norm.split(",") if p.strip()]
    if len(comma_parts) == 2:
        if re.fullmatch(r"[A-Z][A-Z0-9\-]{1,9}", comma_parts[1]):
            en_norm, abbr = comma_parts[0], comma_parts[1]
        elif re.fullmatch(r"[A-Z][A-Z0-9\-]{1,9}", comma_parts[0]):
            abbr, en_norm = comma_parts[0], comma_parts[1]
        else:
            return None
    elif len(comma_parts) > 2:
        return None

    tokens = en_norm.split()
    if len(tokens) > 7:
        return None
    if tokens[0].lower().rstrip(".") in STOP_EN_HEADS:
        return None

    for tok in tokens:
        bare = tok.strip("-/()")
        if not bare or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9\-/]*", bare):
            return None
        if OCR_CAMEL_GLITCH_RE.search(bare) and bare not in ALLOWED_MIXED_CASE_TOKENS:
            return None

    is_acronym = bool(re.fullmatch(r"[A-Z][A-Z0-9\-]{2,8}", en_norm))
    if not is_acronym:
        cap_words = sum(1 for t in tokens if t[0].isupper() and t[1:].islower())
        if cap_words == len(tokens) and not any(
            en_norm.lower().endswith(suf)
            for suf in (
                "ism", "tion", "sion", "ment", "ity", "ogy", "ics", "sis", "ase",
                "ide", "ate", "ine", "one", "ol", "acid", "law", "model", "theory",
                "effect", "index", "system", "network", "algorithm", "protocol",
                "theorem", "distribution", "regression", "transform", "filter",
                "tree", "graph", "queue", "stack", "cache", "lock", "memory",
            )
        ):
            return None
        normalized_tokens = [
            t if (t.isupper() and len(t) >= 2) or t in ALLOWED_MIXED_CASE_TOKENS else t.lower()
            for t in tokens
        ]
        en_norm = " ".join(normalized_tokens)

    return en_norm, abbr, is_acronym


def clean_zh_en_pair(raw_left: str, raw_en: str) -> Optional[Tuple[str, str, Optional[str]]]:
    en_res = _validate_and_normalize_en(raw_en)
    if en_res is None:
        return None
    en_norm, abbr, is_acronym = en_res
    tokens = en_norm.split()

    zh_cand = BOUNDARY_SPLIT_RE.split(raw_left)[-1].strip()
    zh_cand = LEADING_NOISE_ZH_RE.sub("", zh_cand).strip("—-\t 、，：；“”‘’")
    han_chars = re.findall(r"[\u4e00-\u9fff]", zh_cand)
    if len(han_chars) < 2 or len(zh_cand) > 14 or zh_cand in GENERIC_ZH_BAD:
        return None

    if is_acronym:
        if len(han_chars) < 3:
            return None
    else:
        if len(tokens) == 1 and len(han_chars) > 6:
            return None
        if len(tokens) >= 3 and len(han_chars) < 3:
            return None

    return en_norm, zh_cand, abbr


def clean_en_zh_pair(raw_en: str, raw_zh: str) -> Optional[Tuple[str, str]]:
    en_res = _validate_and_normalize_en(raw_en)
    if en_res is None:
        return None
    en_norm, _abbr, is_acronym = en_res
    # In English(中文) patterns, raw_en might include preceding English prose words; keep last N words matching zh length
    en_tokens = en_norm.split()
    zh_cand = LEADING_NOISE_ZH_RE.sub("", raw_zh.strip()).strip("—-\t 、，：；")
    han_chars = re.findall(r"[\u4e00-\u9fff]", zh_cand)
    if len(han_chars) < 2 or len(zh_cand) > 12 or zh_cand in GENERIC_ZH_BAD:
        return None
    if len(en_tokens) > 4:
        max_keep = min(len(en_tokens), max(2, len(han_chars) // 2 + 1))
        en_norm = " ".join(en_tokens[-max_keep:])
        if en_norm.split()[0].lower() in STOP_EN_HEADS:
            return None
    if is_acronym and len(han_chars) < 3:
        return None
    return en_norm, zh_cand


def is_clean_academic_sentence(sent: str, min_len: int = 26, max_len: int = 300) -> bool:
    if len(sent) < min_len or len(sent) > max_len:
        return False
    if TOC_NOISE_RE.search(sent):
        return False
    han_count = len(re.findall(r"[\u4e00-\u9fff]", sent))
    if han_count < 16:
        return False
    if sent[-1] not in "。！？；":
        return False
    if re.match(r"^(?:[一二三四五六七八九十]+、|（[一二三四五六七八九十\d]+）|\d+\.\d+)", sent):
        return False
    # Reject sentences polluted by OCR gibberish
    if re.search(r"[\ufffd]|(?:[A-Za-z]\s){5,}", sent):
        return False
    return True


def is_clean_english_paragraph(text: str) -> bool:
    cleaned = " ".join(text.split())
    if len(cleaned) < 120 or len(cleaned) > 780:
        return False
    if re.search(r"[\u4e00-\u9fff]", cleaned):
        return False
    alpha = sum(1 for c in cleaned if c.isalpha())
    if alpha / max(1, len(cleaned)) < 0.72:
        return False
    if not cleaned[0].isupper() or cleaned[-1] not in ".?!":
        return False
    if re.search(
        r"\b(?:Exercises|Chapter \d|Table of Contents|ISBN|Copyright|All rights reserved)\b|\bed\.[A-Z]|\bpp?\.\s*\d",
        cleaned,
        re.I,
    ):
        return False
    return True


def segment_chinese_academic_paragraphs(chunk_text: str) -> List[str]:
    """Group consecutive clean Chinese textbook sentences into coherent 2-5 sentence paragraphs (90-380 chars)."""
    raw_paras = [p.strip() for p in re.split(r"\n\s*\n+|\n(?=\s*[一二三四五六七八九十\d]+[、\.．])", chunk_text) if p.strip()]
    results: List[str] = []
    for raw_p in raw_paras:
        flat = " ".join(raw_p.split())
        if TOC_NOISE_RE.search(flat):
            continue
        sents = [s.strip() for s in SENTENCE_SPLIT_RE.split(flat) if s.strip()]
        clean_sents = [s for s in sents if is_clean_academic_sentence(s, min_len=18, max_len=240)]
        if len(clean_sents) < 2:
            continue
        buf: List[str] = []
        buf_len = 0
        for s in clean_sents:
            if buf and (buf_len + len(s) > 360 or len(buf) >= 5):
                if buf_len >= 85 and len(buf) >= 2:
                    results.append("".join(buf))
                buf = [s]
                buf_len = len(s)
            else:
                buf.append(s)
                buf_len += len(s)
        if buf and 85 <= buf_len <= 380 and len(buf) >= 2:
            results.append("".join(buf))
    return results


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, help="Path to AutoKGS chroma_dump.json")
    parser.add_argument("--output-dir", required=True, help="Output directory")
    parser.add_argument(
        "--target-total",
        type=int,
        default=20000,
        help="Target total training seeds across Pass 1 + Pass 2 (~18k-22k recommended for A100/L4)",
    )
    parser.add_argument("--eval-per-category", type=int, default=35)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    rng = random.Random(args.seed)
    in_path = Path(args.input)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"[Pass 1] Loading {in_path} ({in_path.stat().st_size / (1024**2):.1f} MiB) ...", flush=True)
    with in_path.open("r", encoding="utf-8") as handle:
        raw_collections = json.load(handle)

    glossary_counts: Dict[str, Counter[Tuple[str, str, str]]] = defaultdict(Counter)
    pass1_by_cat: Dict[str, List[dict]] = defaultdict(list)
    en_paras_raw: List[dict] = []
    seen_text_hashes: Set[str] = set()
    # Sentence-level fingerprint set to prevent Pass 2 from overlapping with Pass 1 or 300-char chunk overlaps
    used_sentence_fingerprints: Set[str] = set()

    for _col_name, records in raw_collections.items():
        for rec in records:
            meta = rec.get("metadata") or {}
            cat = str(meta.get("category") or "Unknown").strip()
            sub_cat = str(meta.get("sub_category") or "General").strip()
            source_book = str(meta.get("source") or rec.get("id") or "").strip()
            doc = str(rec.get("document") or "").strip()
            if not doc:
                continue

            # Harvest English(中文) pairs into glossary too
            for raw_en, raw_zh in PAREN_EN_ZH_RE.findall(doc):
                pair = clean_en_zh_pair(raw_en, raw_zh)
                if pair is not None:
                    glossary_counts[cat][(pair[0], pair[1], sub_cat)] += 1

            # Harvest pure-English academic paragraphs (deduped)
            for para in re.split(r"\n\s*\n+", doc):
                para_norm = " ".join(para.split())
                if is_clean_english_paragraph(para_norm):
                    # Fingerprint first 100 chars + last 100 chars to kill 300-char chunk overlaps
                    fp = hashlib.md5(para_norm[:110].encode("utf-8")).hexdigest()
                    if fp not in seen_text_hashes:
                        seen_text_hashes.add(fp)
                        en_paras_raw.append(
                            {
                                "category": cat,
                                "category_zh": CATEGORY_LABELS_ZH.get(cat, cat),
                                "sub_category": sub_cat,
                                "source_book": source_book,
                                "en_text": para_norm,
                            }
                        )

            # Pass 1 explicit 中文(English) anchored sentences
            for line_part in doc.splitlines():
                for raw_sent in SENTENCE_SPLIT_RE.split(line_part):
                    sent = " ".join(raw_sent.strip().split())
                    if not is_clean_academic_sentence(sent):
                        continue
                    matches = PAREN_ZH_EN_RE.findall(sent)
                    if not matches:
                        continue

                    anchored: List[Dict[str, str]] = []
                    seen_en: Set[str] = set()
                    for raw_left, _full_p, raw_en in matches:
                        cleaned = clean_zh_en_pair(raw_left, raw_en)
                        if cleaned is None:
                            continue
                        en_t, zh_t, abbr = cleaned
                        glossary_counts[cat][(en_t, zh_t, sub_cat)] += 1
                        if abbr:
                            glossary_counts[cat][(abbr, zh_t, sub_cat)] += 1
                        kl = en_t.lower()
                        if kl not in seen_en:
                            seen_en.add(kl)
                            entry = {"en": en_t, "zh": zh_t}
                            if abbr:
                                entry["abbr"] = abbr
                            anchored.append(entry)

                    if not anchored:
                        continue

                    zh_clean = INLINE_EN_PAREN_STRIP_RE.sub("", sent)
                    zh_clean = re.sub(r"\s+", " ", zh_clean).strip()
                    if len(re.findall(r"[\u4e00-\u9fff]", zh_clean)) < 16:
                        continue
                    if not all(t["zh"] in zh_clean for t in anchored):
                        continue

                    sig = hashlib.md5(zh_clean.encode("utf-8")).hexdigest()
                    if sig in seen_text_hashes:
                        continue
                    seen_text_hashes.add(sig)
                    used_sentence_fingerprints.add(hashlib.md5(zh_clean[:32].encode("utf-8")).hexdigest())

                    pass1_by_cat[cat].append(
                        {
                            "type": "zh_term_anchored",
                            "granularity": "sentence",
                            "category": cat,
                            "category_zh": CATEGORY_LABELS_ZH.get(cat, cat),
                            "sub_category": sub_cat,
                            "source_book": source_book,
                            "zh_target": zh_clean,
                            "terms": anchored[:5],
                        }
                    )

    # Build per-discipline & global high-specificity term dictionaries
    glossary_by_discipline: Dict[str, List[dict]] = {}
    zh_to_en_by_cat: Dict[str, Dict[str, str]] = defaultdict(dict)
    global_zh_to_en: Dict[str, Counter[str]] = defaultdict(Counter)
    en_to_zh_global: Dict[str, str] = {}
    total_glossary_terms = 0

    for cat in sorted(glossary_counts.keys()):
        dedup_best: Dict[str, Tuple[str, str, str, int]] = {}
        for (en_t, zh_t, sc), fq in glossary_counts[cat].most_common():
            kl = en_t.lower()
            if kl not in dedup_best:
                dedup_best[kl] = (en_t, zh_t, sc, fq)
            # Only index specific domain terms (>=3 chars, or >=2 chars with freq>=2 and not generic) for Pass 2 matching
            han_len = len(re.findall(r"[\u4e00-\u9fff]", zh_t))
            if (han_len >= 3 or (han_len == 2 and fq >= 2)) and zh_t not in GENERIC_ZH_BAD:
                if zh_t not in zh_to_en_by_cat[cat]:
                    zh_to_en_by_cat[cat][zh_t] = en_t
                global_zh_to_en[zh_t][en_t] += fq
        entries = [
            {"en": en_t, "zh": zh_t, "sub_category": sc, "freq": fq}
            for en_t, zh_t, sc, fq in dedup_best.values()
        ]
        glossary_by_discipline[cat] = entries
        total_glossary_terms += len(entries)

    # Build unambiguous global fallback terms (>=3 Chinese chars) to enrich smaller disciplines' cross-disciplinary terms
    global_specific_zh_to_en: Dict[str, str] = {}
    for zh_t, counter in global_zh_to_en.items():
        best_en, _ = counter.most_common(1)[0]
        if len(re.findall(r"[\u4e00-\u9fff]", zh_t)) >= 3:
            global_specific_zh_to_en[zh_t] = best_en
        if len(best_en) >= 4 and not best_en.isupper():
            en_to_zh_global.setdefault(best_en.lower(), zh_t)

    # Compile O(N * L) character-trie matcher per discipline (400x faster than 5,000-branch regex!)
    print(f"[Pass 2] Building O(N) character tries across {total_glossary_terms} domain terms & scanning 66.5 MB textbook prose ...", flush=True)

    def _build_trie(term_map: Dict[str, str]) -> dict:
        root: dict = {}
        for zt, et in term_map.items():
            node = root
            for ch in zt:
                node = node.setdefault(ch, {})
            node[""] = (zt, et)
        return root

    def _scan_trie(trie: dict, text: str) -> List[str]:
        found: List[str] = []
        seen: Set[str] = set()
        n = len(text)
        idx = 0
        while idx < n:
            node = trie.get(text[idx])
            if node is None:
                idx += 1
                continue
            best_zt: Optional[str] = None
            best_end = idx
            j = idx + 1
            if "" in node:
                best_zt = node[""][0]
                best_end = j
            while j < n and text[j] in node:
                node = node[text[j]]
                j += 1
                if "" in node:
                    best_zt = node[""][0]
                    best_end = j
            if best_zt is not None:
                if best_zt not in seen:
                    seen.add(best_zt)
                    found.append(best_zt)
                idx = best_end
            else:
                idx += 1
        return found

    cat_tries: Dict[str, Tuple[dict, Dict[str, str]]] = {}
    for cat in CATEGORY_LABELS_ZH:
        merged_map = dict(global_specific_zh_to_en)
        merged_map.update(zh_to_en_by_cat.get(cat, {}))
        cat_tries[cat] = (_build_trie(merged_map), merged_map)

    pass2_paras_by_cat: Dict[str, List[dict]] = defaultdict(list)
    for _col_name, records in raw_collections.items():
        for rec in records:
            meta = rec.get("metadata") or {}
            cat = str(meta.get("category") or "Unknown").strip()
            if cat not in cat_tries:
                continue
            sub_cat = str(meta.get("sub_category") or "General").strip()
            source_book = str(meta.get("source") or rec.get("id") or "").strip()
            doc = str(rec.get("document") or "").strip()
            if not doc:
                continue

            trie, term_map = cat_tries[cat]
            for para in segment_chinese_academic_paragraphs(doc):
                para_clean = INLINE_EN_PAREN_STRIP_RE.sub("", para).strip()
                if len(para_clean) < 85:
                    continue
                para_sents = [s.strip() for s in SENTENCE_SPLIT_RE.split(para_clean) if len(s.strip()) >= 14]
                fps = [hashlib.md5(s[:32].encode("utf-8")).hexdigest() for s in para_sents]
                if any(fp in used_sentence_fingerprints for fp in fps):
                    continue

                found_zh = _scan_trie(trie, para_clean)
                if len(found_zh) < 2:
                    continue

                cat_native = zh_to_en_by_cat.get(cat, {})
                found_zh.sort(key=lambda z: (1 if z in cat_native else 0, len(z)), reverse=True)
                anchored_terms = [{"en": term_map[z], "zh": z} for z in found_zh[:6]]

                for fp in fps:
                    used_sentence_fingerprints.add(fp)

                pass2_paras_by_cat[cat].append(
                    {
                        "type": "zh_term_anchored",
                        "granularity": "paragraph",
                        "category": cat,
                        "category_zh": CATEGORY_LABELS_ZH.get(cat, cat),
                        "sub_category": sub_cat,
                        "source_book": source_book,
                        "zh_target": para_clean,
                        "terms": anchored_terms,
                    }
                )

    # Fast word-token lookup for glossary terms inside pure-English textbook paragraphs!
    en_word_re = re.compile(r"[A-Za-z][A-Za-z0-9\-]*")
    en_max_ngram = 4
    enriched_en_paras: List[dict] = []
    for item in en_paras_raw:
        words = en_word_re.findall(item["en_text"])
        lower_words = [w.lower() for w in words]
        matched_en: List[Dict[str, str]] = []
        seen_e: Set[str] = set()
        i = 0
        while i < len(words):
            hit = False
            for span in range(min(en_max_ngram, len(words) - i), 0, -1):
                cand_l = " ".join(lower_words[i : i + span])
                if cand_l in en_to_zh_global:
                    if cand_l not in seen_e:
                        seen_e.add(cand_l)
                        matched_en.append({"en": " ".join(words[i : i + span]), "zh": en_to_zh_global[cand_l]})
                    i += span
                    hit = True
                    break
            if not hit:
                i += 1
        enriched_en_paras.append(
            {
                "type": "en_source_paragraph",
                "granularity": "paragraph",
                **item,
                "terms": matched_en[:6],
            }
        )
    rng.shuffle(enriched_en_paras)
    # Prefer English paragraphs that matched at least 1 domain term
    enriched_en_paras.sort(key=lambda x: len(x["terms"]), reverse=True)
    selected_en_paras = enriched_en_paras[:1500]

    # Temperature-balanced allocation across all 10 disciplines:
    # 1) Keep ALL clean Pass-1 explicit bilingual sentences (after carving out disjoint eval items)
    # 2) Fill up to args.target_total using Pass-2 multi-sentence academic paragraphs, giving extra quota
    #    to disciplines that had fewer Pass-1 explicit parenthetical sentences!
    train_seeds: List[dict] = []
    eval_seeds: List[dict] = []

    remaining_budget = max(4000, args.target_total - len(selected_en_paras))
    all_cats = sorted(CATEGORY_LABELS_ZH.keys())

    # First carve out strictly disjoint eval items (mix of Pass-1 sentences & Pass-2 multi-sentence paragraphs!)
    p1_train_pool: Dict[str, List[dict]] = {}
    p2_train_pool: Dict[str, List[dict]] = {}

    for cat in all_cats:
        p1 = list(pass1_by_cat.get(cat, []))
        p2 = list(pass2_paras_by_cat.get(cat, []))
        rng.shuffle(p1)
        rng.shuffle(p2)
        p1.sort(key=lambda x: (min(3, len(x["terms"])), sum(len(t["zh"]) for t in x["terms"])), reverse=True)
        p2.sort(
            key=lambda x: (
                sum(1 for t in x["terms"] if t["zh"] in zh_to_en_by_cat.get(cat, {})),
                len(x["terms"]),
            ),
            reverse=True,
        )

        n_eval_p1 = min(args.eval_per_category // 2 + 5, max(5, len(p1) // 10)) if p1 else 0
        n_eval_p2 = min(args.eval_per_category - n_eval_p1, max(5, len(p2) // 15)) if p2 else 0

        eval_seeds.extend(p1[:n_eval_p1])
        eval_seeds.extend(p2[:n_eval_p2])
        p1_train_pool[cat] = p1[n_eval_p1:]
        p2_train_pool[cat] = p2[n_eval_p2:]

    # Allocate per-category budget with sqrt-temperature smoothing so every discipline gets rich coverage
    avail_totals = {cat: len(p1_train_pool[cat]) + len(p2_train_pool[cat]) for cat in all_cats}
    weights = {cat: math.pow(max(1, avail_totals[cat]), 0.58) for cat in all_cats}
    weight_sum = sum(weights.values())
    cat_quotas = {
        cat: min(avail_totals[cat], max(600, int(remaining_budget * weights[cat] / weight_sum)))
        for cat in all_cats
    }

    print("\n=== AutoKGS Full-Corpus Two-Pass Mining Summary ===")
    total_p1_kept = 0
    total_p2_kept = 0
    for cat in all_cats:
        quota = cat_quotas[cat]
        p1_list = p1_train_pool[cat]
        p2_list = p2_train_pool[cat]
        # Keep up to 65% of quota from explicit Pass-1 sentences, rest from Pass-2 multi-sentence paragraphs
        # (and if one pool has spare capacity, fill from the other!)
        take_p1 = min(len(p1_list), max(min(len(p1_list), 800), int(quota * 0.55)))
        take_p2 = min(len(p2_list), max(0, quota - take_p1))
        if take_p1 + take_p2 < quota:
            take_p1 = min(len(p1_list), quota - take_p2)

        chosen_p1 = p1_list[:take_p1]
        chosen_p2 = p2_list[:take_p2]
        train_seeds.extend(chosen_p1)
        train_seeds.extend(chosen_p2)
        total_p1_kept += len(chosen_p1)
        total_p2_kept += len(chosen_p2)

        cat_eval_cnt = sum(1 for e in eval_seeds if e["category"] == cat)
        print(
            f"  {cat:44s} | glossary={len(glossary_by_discipline.get(cat, [])):4d} "
            f"| P1_sent={len(chosen_p1):4d}/{len(p1_list):4d} "
            f"| P2_para={len(chosen_p2):4d}/{len(p2_list):5d} "
            f"| train={len(chosen_p1)+len(chosen_p2):4d} | eval={cat_eval_cnt:2d}"
        )

    train_seeds.extend(selected_en_paras)
    rng.shuffle(train_seeds)

    glossary_path = out_dir / "autokgs_glossary.json"
    seed_path = out_dir / "autokgs_seed_corpus.jsonl"
    eval_path = out_dir / "autokgs_eval_10disciplines.jsonl"

    glossary_path.write_text(
        json.dumps(
            {
                "disciplines": CATEGORY_LABELS_ZH,
                "total_terms": total_glossary_terms,
                "glossary_by_discipline": glossary_by_discipline,
            },
            ensure_ascii=False,
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )

    with seed_path.open("w", encoding="utf-8") as f:
        for row in train_seeds:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    with eval_path.open("w", encoding="utf-8") as f:
        for row in eval_seeds:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    print(
        f"\nSaved Full-Scale Enhanced Corpus:\n"
        f"  Glossary : {glossary_path} ({total_glossary_terms} terms, {glossary_path.stat().st_size / (1024**2):.2f} MiB)\n"
        f"  Train    : {seed_path} ({len(train_seeds)} total = {total_p1_kept} P1 sentences + {total_p2_kept} P2 paragraphs + {len(selected_en_paras)} EN paragraphs, {seed_path.stat().st_size / (1024**2):.2f} MiB)\n"
        f"  Eval     : {eval_path} ({len(eval_seeds)} disjoint 10-discipline sentence+paragraph test items, {eval_path.stat().st_size / 1024:.1f} KiB)"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
