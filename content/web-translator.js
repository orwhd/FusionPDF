(() => {
  "use strict";

  // Avoid running inside FusionPDF's dedicated PDF reader view or double-injecting.
  if (
    globalThis.__FUSIONPDF_WEB_TRANSLATOR_INITIALIZED__ ||
    (document.querySelector("#pdfScroller.pdf-scroller") &&
      document.querySelector("#homeView.home-view"))
  ) {
    return;
  }
  globalThis.__FUSIONPDF_WEB_TRANSLATOR_INITIALIZED__ = true;

  const STORAGE_KEYS = {
    enabled: "fusionpdf.webEnabled",
    showHotzones: "fusionpdf.webShowHotzones",
    imageOcr: "fusionpdf.webImageOcr",
    targetLanguage: "fusionpdf.selectedLanguage",
    fontSize: "fusionpdf.translationFontSize",
    apiBaseUrl: "fusionpdf.webApiBaseUrl",
  };

  const DEFAULT_SETTINGS = {
    enabled: true,
    showHotzones: true,
    imageOcr: true,
    targetLanguage: "Simplified Chinese",
    fontSize: 12,
    apiBaseUrl: "http://127.0.0.1:18100/api/v2",
  };

  const EDGE_THICKNESS = 7;
  const EDGE_OUTSET = 5;
  const EDGE_INSET = EDGE_THICKNESS - EDGE_OUTSET; // 2px inside bounding rect
  const WORD_HOVER_DWELL_MS = 0;
  const HOVER_DWELL_MS = 500;
  const STICKY_WORD_MARGIN_X = 24;
  const STICKY_WORD_MARGIN_Y = 14;
  const STICKY_PARA_MARGIN = 18;
  const EXIT_GRACE_MS = 45;
  const MAX_VISIBLE_PARAGRAPHS = 60;
  const SCAN_BATCH_SIZE = 12;

  const BLOCK_SELECTOR =
    "p, li, blockquote, dd, dt, figcaption, td, th, h1, h2, h3, h4, h5, h6, article div, main div, section div";
  const EXCLUDED_ANCESTOR_SELECTOR =
    "script, style, noscript, svg, canvas, video, audio, iframe, nav, header, footer, button, input, textarea, select, pre, code, kbd, samp, [contenteditable='true'], [aria-hidden='true']";
  const CHILD_BLOCK_SELECTOR =
    "p, li, blockquote, dd, dt, figcaption, h1, h2, h3, h4, h5, h6, article, section, ul, ol, table, div";
  const SKIP_TEXT_PARENT_SELECTOR =
    "script, style, noscript, svg, code, pre, kbd, samp, button, input, textarea, select";
  const PDF_TEXT_LAYER_SELECTOR =
    '.textLayer, [class*="textLayer"], [class*="text-layer"], [class*="text_layer"], .pdf-text-layer, [data-text-layer], .text-selection-layer';
  const SENTENCE_END_RE = /[.!?。！？:：]$/;
  const BULLET_START_RE = /^(?:[•●○▪▫‣·*\-–—]|\(?\d{1,3}[.)]|[A-Za-z][.)])\s/;
  const LOWER_LATIN_START_RE = /^[a-z\u00DF-\u024F]/;

  const CJK_STOP_PARTICLES = new Set(
    Array.from("的了是在和与及或对将把被从向于为以而但并等之其所"),
  );
  const LATIN_WORD_RE = /[A-Za-z\u00C0-\u024F0-9]+(?:[-'’][A-Za-z\u00C0-\u024F0-9]+)*/g;
  const HAS_ALPHA_RE = /[A-Za-z\u00C0-\u024F]/;
  const CJK_RUN_RE = /[\u4E00-\u9FFF\u3400-\u4DBF\u3040-\u30FF\uAC00-\uD7AF]+/g;
  const HAS_CJK_CHAR_RE = /[\u4E00-\u9FFF\u3400-\u4DBF\u3040-\u30FF\uAC00-\uD7AF]/;

  function normalizeText(raw) {
    return String(raw || "").replace(/\s+/g, " ").trim();
  }

  function tokenizeTextSegment(text) {
    const tokens = [];
    if (!text) {
      return tokens;
    }

    LATIN_WORD_RE.lastIndex = 0;
    let match;
    while ((match = LATIN_WORD_RE.exec(text)) !== null) {
      const value = match[0];
      if (!HAS_ALPHA_RE.test(value)) {
        continue;
      }
      tokens.push({
        text: value,
        start: match.index,
        end: match.index + value.length,
      });
    }

    CJK_RUN_RE.lastIndex = 0;
    while ((match = CJK_RUN_RE.exec(text)) !== null) {
      const run = match[0];
      const baseIndex = match.index;
      let clauseStart = -1;
      const clauses = [];

      for (let i = 0; i < run.length; i += 1) {
        const ch = run[i];
        if (CJK_STOP_PARTICLES.has(ch)) {
          if (clauseStart >= 0) {
            clauses.push([clauseStart, i]);
            clauseStart = -1;
          }
        } else if (clauseStart < 0) {
          clauseStart = i;
        }
      }
      if (clauseStart >= 0) {
        clauses.push([clauseStart, run.length]);
      }

      for (const [startIdx, endIdx] of clauses) {
        let pos = startIdx;
        while (pos < endIdx) {
          const rem = endIdx - pos;
          const step = rem === 3 ? 3 : rem >= 2 ? 2 : 1;
          tokens.push({
            text: run.slice(pos, pos + step),
            start: baseIndex + pos,
            end: baseIndex + pos + step,
          });
          pos += step;
        }
      }
    }

    tokens.sort((a, b) => a.start - b.start);
    return tokens;
  }

  function pointInRect(x, y, rect) {
    return x >= rect.left && x <= rect.right && y >= rect.top && y <= rect.bottom;
  }

  const COMMON_ABBREV_RE =
    /(?:^|[\s(\["'“‘])(?:e\.g|i\.e|et al|al|fig|figs|eq|eqs|sec|secs|ref|refs|no|vol|dr|prof|mr|mrs|ms|vs|cf|etc|st|inc|ltd|jr|sr|dept|approx|jan|feb|mar|apr|jun|jul|aug|sep|sept|oct|nov|dec|[A-Z])\.$/i;

  function splitSentencesWithSpans(paragraphText) {
    const text = String(paragraphText || "");
    if (!text.trim()) {
      return [];
    }
    const spans = [];
    let start = 0;
    const len = text.length;

    const pushSpan = (endIdx) => {
      let s = start;
      let e = endIdx;
      while (s < e && /\s/.test(text[s])) s += 1;
      while (e > s && /\s/.test(text[e - 1])) e -= 1;
      if (e > s) {
        const rawSlice = text.slice(s, e);
        const cleanText = rawSlice.replace(/[;；]+$/, "").trim() || rawSlice;
        spans.push({
          index: spans.length,
          text: cleanText,
          start: s,
          end: e,
        });
      }
      start = endIdx;
    };

    for (let i = 0; i < len; i += 1) {
      const ch = text[i];
      if (ch === "。" || ch === "！" || ch === "？" || ch === "；") {
        let endIdx = i + 1;
        while (endIdx < len && /[”’"'\)\]\u300D\u300F\u3011]/.test(text[endIdx])) {
          endIdx += 1;
        }
        pushSpan(endIdx);
        i = endIdx - 1;
        continue;
      }
      if (ch === "." || ch === "!" || ch === "?" || ch === ";") {
        // Avoid splitting decimal numbers like 3.14 or dotted identifiers like v1.2.
        if (ch === "." && i > 0 && i + 1 < len && /\d/.test(text[i - 1]) && /\d/.test(text[i + 1])) {
          continue;
        }
        // Avoid splitting inside ellipsis "...".
        if (ch === "." && (text[i + 1] === "." || text[i - 1] === ".")) {
          continue;
        }
        let endIdx = i + 1;
        while (endIdx < len && /[”’"'\)\]]/.test(text[endIdx])) {
          endIdx += 1;
        }
        const atEnd = endIdx >= len;
        const followedBySpace = !atEnd && /\s/.test(text[endIdx]);
        if (!atEnd && !followedBySpace) {
          continue;
        }
        if (ch === ".") {
          const prefix = text.slice(start, i + 1);
          if (COMMON_ABBREV_RE.test(prefix)) {
            continue;
          }
        }
        pushSpan(endIdx);
        i = endIdx - 1;
      }
    }
    if (start < len) {
      pushSpan(len);
    }
    if (!spans.length) {
      const trimmed = text.trim();
      const s = text.indexOf(trimmed);
      spans.push({
        index: 0,
        text: trimmed,
        start: Math.max(0, s),
        end: Math.max(0, s) + trimmed.length,
      });
    }
    return spans;
  }

  function mergeWordsIntoLineRects(words, includeSentenceZone = false) {
    if (!words.length) {
      return [];
    }
    const sorted = [...words].sort((a, b) => a.top - b.top || a.left - b.left);
    const lines = [];
    for (const w of sorted) {
      const wTop = w.top;
      const wBottom =
        includeSentenceZone && w.sentenceZone ? Math.max(w.bottom, w.sentenceZone.bottom) : w.bottom;
      const wHeight = Math.max(1, w.bottom - w.top);
      let matched = null;
      for (const ln of lines) {
        const lHeight = Math.max(1, ln._wordBottom - ln.top);
        const overlap = Math.min(ln._wordBottom, w.bottom) - Math.max(ln.top, wTop);
        if (overlap >= Math.min(wHeight, lHeight) * 0.4) {
          matched = ln;
          break;
        }
      }
      if (matched) {
        if (w.left < matched.left) matched.left = w.left;
        if (wTop < matched.top) matched.top = wTop;
        if (w.right > matched.right) matched.right = w.right;
        if (w.bottom > matched._wordBottom) matched._wordBottom = w.bottom;
        if (wBottom > matched.bottom) matched.bottom = wBottom;
      } else {
        lines.push({
          left: w.left,
          top: wTop,
          right: w.right,
          bottom: wBottom,
          _wordBottom: w.bottom,
        });
      }
    }
    return lines.map(({ _wordBottom, ...r }) => ({
      ...r,
      width: Math.max(1, r.right - r.left),
      height: Math.max(1, r.bottom - r.top),
    }));
  }

  function annotateEntrySentences(entry) {
    const text = String(entry?.text || "");
    const words = Array.isArray(entry?.words) ? entry.words : [];
    const spans = splitSentencesWithSpans(text);
    const sentences = spans.map((s) => ({
      index: s.index,
      text: s.text,
      start: s.start,
      end: s.end,
      words: [],
      lineRects: [],
      zoneRects: [],
    }));
    if (!sentences.length) {
      entry.sentences = [];
      return entry;
    }

    const lowerText = text.toLowerCase();
    let cursor = 0;
    let lastSentIdx = 0;

    for (const w of words) {
      const token = String(w.word || "");
      let foundAt = -1;
      if (token) {
        foundAt = text.indexOf(token, cursor);
        if (foundAt < 0) {
          foundAt = lowerText.indexOf(token.toLowerCase(), cursor);
        }
        if (foundAt < 0 && cursor > 0) {
          const backStart = Math.max(0, cursor - token.length - 8);
          foundAt = lowerText.indexOf(token.toLowerCase(), backStart);
        }
      }

      let sentIdx = lastSentIdx;
      if (foundAt >= 0) {
        for (let sIdx = 0; sIdx < sentences.length; sIdx += 1) {
          if (foundAt >= sentences[sIdx].start && foundAt < sentences[sIdx].end) {
            sentIdx = sIdx;
            break;
          }
          if (foundAt >= sentences[sIdx].end && sIdx === sentences.length - 1) {
            sentIdx = sIdx;
          }
        }
        if (foundAt >= cursor) {
          cursor = foundAt + token.length;
        }
      }
      lastSentIdx = sentIdx;
      w.sentenceIndex = sentIdx;
      w.sentenceText = sentences[sentIdx].text;
      sentences[sentIdx].words.push(w);
    }

    for (const sent of sentences) {
      sent.lineRects = mergeWordsIntoLineRects(sent.words, false);
      sent.zoneRects = mergeWordsIntoLineRects(sent.words, true);
    }
    entry.sentences = sentences;
    return entry;
  }

  function computeLineBands(words) {
    if (!words.length) {
      return [];
    }
    const sorted = [...words].sort((a, b) => a.top - b.top || a.left - b.left);
    const bands = [];
    for (const w of sorted) {
      const wHeight = Math.max(1, w.bottom - w.top);
      let matched = null;
      for (const band of bands) {
        const bHeight = Math.max(1, band.bottom - band.top);
        const overlap = Math.min(band.bottom, w.bottom) - Math.max(band.top, w.top);
        if (overlap >= Math.min(wHeight, bHeight) * 0.4) {
          matched = band;
          break;
        }
      }
      if (matched) {
        if (w.left < matched.left) matched.left = w.left;
        if (w.top < matched.top) matched.top = w.top;
        if (w.right > matched.right) matched.right = w.right;
        if (w.bottom > matched.bottom) matched.bottom = w.bottom;
        matched.width = Math.max(1, matched.right - matched.left);
        matched.height = Math.max(1, matched.bottom - matched.top);
        matched._words.push(w);
      } else {
        bands.push({
          left: w.left,
          top: w.top,
          right: w.right,
          bottom: w.bottom,
          width: Math.max(1, w.right - w.left),
          height: wHeight,
          _words: [w],
        });
      }
    }

    // Keep word boxes tight to their own glyph rects (no downward word extension).
    // Attach an outer-bottom sentence hotzone strip directly beneath each word box
    // to translate the enclosing sentence, and extend lineBands over that strip
    // so inter-line areas never trigger full-paragraph translation.
    bands.sort((a, b) => a.top - b.top);
    const interLineGaps = [];
    for (let i = 0; i < bands.length - 1; i += 1) {
      const gap = bands[i + 1].top - bands[i].bottom;
      const maxH = Math.max(bands[i].height, bands[i + 1].height);
      if (gap > 0 && gap <= maxH * 1.6) {
        interLineGaps.push(gap);
      }
    }
    interLineGaps.sort((a, b) => a - b);
    const defaultStripH = interLineGaps.length
      ? Math.max(5, Math.min(10, interLineGaps[Math.floor(interLineGaps.length / 2)]))
      : Math.max(5, Math.min(9, Math.round((bands[0]?.height || 18) * 0.38)));

    for (let i = 0; i < bands.length; i += 1) {
      const curr = bands[i];
      const next = i + 1 < bands.length ? bands[i + 1] : null;
      let stripBottom = curr.bottom + defaultStripH;
      if (next) {
        const gap = next.top - curr.bottom;
        const maxH = Math.max(curr.height, next.height);
        if (gap > 0 && gap <= maxH * 1.6) {
          stripBottom = next.top;
        } else if (gap > maxH * 1.6) {
          stripBottom = curr.bottom + defaultStripH;
        } else {
          stripBottom = curr.bottom + Math.max(4, Math.min(6, defaultStripH));
        }
      }

      let maxZoneBottom = curr.bottom;
      for (const w of curr._words) {
        const szTop = w.bottom;
        const szBottom = Math.max(szTop + 2, stripBottom);
        w.sentenceZone = {
          left: w.left,
          top: szTop,
          right: w.right,
          bottom: szBottom,
          width: Math.max(1, w.right - w.left),
          height: Math.max(1, szBottom - szTop),
        };
        if (szBottom > maxZoneBottom) {
          maxZoneBottom = szBottom;
        }
      }
      curr.bottom = maxZoneBottom;
      curr.height = Math.max(1, curr.bottom - curr.top);
    }

    return bands.map(({ _words, ...band }) => band);
  }

  function hitTestHotzones(x, y, entries) {
    // Priority 1: Explicit word box hit always wins.
    for (let pIdx = 0; pIdx < entries.length; pIdx += 1) {
      const entry = entries[pIdx];
      const b = entry.rect;
      if (
        x < b.left - 2 ||
        x > b.right + 2 ||
        y < b.top - 2 ||
        y > b.bottom + 2
      ) {
        continue;
      }
      for (let wIdx = 0; wIdx < entry.words.length; wIdx += 1) {
        const wordBox = entry.words[wIdx];
        if (pointInRect(x, y, wordBox)) {
          return {
            mode: "word",
            entry,
            paragraphIndex: pIdx,
            wordIndex: wIdx,
            sentenceIndex: Number.isInteger(wordBox.sentenceIndex)
              ? wordBox.sentenceIndex
              : 0,
            sentenceText: wordBox.sentenceText || entry.text,
            word: wordBox.word,
            outlineRect: wordBox,
            outlineRects: [wordBox],
          };
        }
      }
    }

    // Priority 2: Outer-bottom strip beneath a word box translates the enclosing sentence.
    for (let pIdx = 0; pIdx < entries.length; pIdx += 1) {
      const entry = entries[pIdx];
      const b = entry.rect;
      if (
        x < b.left - 2 ||
        x > b.right + 2 ||
        y < b.top - 2 ||
        y > b.bottom + 14
      ) {
        continue;
      }
      for (let wIdx = 0; wIdx < entry.words.length; wIdx += 1) {
        const wordBox = entry.words[wIdx];
        const sz = wordBox.sentenceZone;
        if (sz && pointInRect(x, y, sz)) {
          const sentIdx = Number.isInteger(wordBox.sentenceIndex)
            ? wordBox.sentenceIndex
            : 0;
          const sentObj = entry.sentences?.[sentIdx] || null;
          const sentenceText = sentObj?.text || wordBox.sentenceText || entry.text;
          const outlineRects = sentObj?.lineRects?.length ? sentObj.lineRects : [wordBox];
          const stickyRects = sentObj?.zoneRects?.length ? sentObj.zoneRects : [sz];
          return {
            mode: "sentence",
            entry,
            paragraphIndex: pIdx,
            wordIndex: wIdx,
            sentenceIndex: sentIdx,
            sentenceText,
            word: wordBox.word,
            triggerRect: sz,
            outlineRect: outlineRects[0],
            outlineRects,
            stickyRects,
          };
        }
      }
    }

    // Priority 3: Paragraph outer area outside text+sentence line bands triggers full-paragraph translation.
    // Inter-word spaces inside a line band have NO hotzone ("词之间没有热区").
    for (let pIdx = 0; pIdx < entries.length; pIdx += 1) {
      const entry = entries[pIdx];
      const b = entry.rect;
      const outer = {
        left: b.left - EDGE_OUTSET,
        top: b.top - EDGE_OUTSET,
        right: b.right + EDGE_OUTSET,
        bottom: b.bottom + EDGE_OUTSET,
      };
      if (!pointInRect(x, y, outer)) {
        continue;
      }
      const lineBands = entry.lineBands || computeLineBands(entry.words || []);
      let insideLineBand = false;
      for (let lIdx = 0; lIdx < lineBands.length; lIdx += 1) {
        if (pointInRect(x, y, lineBands[lIdx])) {
          insideLineBand = true;
          break;
        }
      }
      if (!insideLineBand) {
        return {
          mode: "paragraph",
          entry,
          paragraphIndex: pIdx,
          wordIndex: -1,
          sentenceIndex: -1,
          sentenceText: "",
          word: "",
          outlineRect: outer,
          outlineRects: [outer],
        };
      }
    }

    return null;
  }

  function mergeAdjacentWordFragments(rawWords) {
    if (rawWords.length <= 1) {
      return rawWords.map((w) => ({ ...w }));
    }
    const sorted = [...rawWords].sort((a, b) => a.top - b.top || a.left - b.left);
    const rows = [];
    for (const w of sorted) {
      const wH = Math.max(1, w.bottom - w.top);
      let row = null;
      for (const candidate of rows) {
        const overlap =
          Math.min(candidate.bottom, w.bottom) - Math.max(candidate.top, w.top);
        if (overlap >= Math.min(wH, candidate.height) * 0.45) {
          row = candidate;
          break;
        }
      }
      if (row) {
        row.items.push({ ...w });
        row.top = Math.min(row.top, w.top);
        row.bottom = Math.max(row.bottom, w.bottom);
        row.height = Math.max(1, row.bottom - row.top);
      } else {
        rows.push({
          top: w.top,
          bottom: w.bottom,
          height: wH,
          items: [{ ...w }],
        });
      }
    }

    const merged = [];
    for (const row of rows) {
      row.items.sort((a, b) => a.left - b.left);
      for (const curr of row.items) {
        const prev = merged.length ? merged[merged.length - 1] : null;
        if (prev) {
          const minH = Math.min(prev.height || 10, curr.height || 10);
          const vOverlap =
            Math.min(prev.bottom, curr.bottom) - Math.max(prev.top, curr.top);
          const hGap = curr.left - prev.right;
          const bothLatin =
            HAS_ALPHA_RE.test(prev.word) &&
            HAS_ALPHA_RE.test(curr.word) &&
            !CJK_RUN_RE.test(prev.word) &&
            !CJK_RUN_RE.test(curr.word);
          if (
            bothLatin &&
            vOverlap >= minH * 0.45 &&
            hGap >= -2 &&
            hGap <= Math.max(1.2, minH * 0.12) &&
            !prev.hadTrailingSpace
          ) {
            prev.word = `${prev.word}${curr.word}`;
            prev.left = Math.min(prev.left, curr.left);
            prev.top = Math.min(prev.top, curr.top);
            prev.right = Math.max(prev.right, curr.right);
            prev.bottom = Math.max(prev.bottom, curr.bottom);
            prev.width = Math.max(1, prev.right - prev.left);
            prev.height = Math.max(1, prev.bottom - prev.top);
            prev.trailingHyphen = Boolean(curr.trailingHyphen);
            prev.hadTrailingSpace = Boolean(curr.hadTrailingSpace);
            prev.trailingPunct = curr.trailingPunct || "";
            continue;
          }
        }
        merged.push(curr);
      }
    }
    return merged;
  }

  function groupPdfWordsIntoLines(rawWords) {
    const words = mergeAdjacentWordFragments(rawWords);
    if (!words.length) {
      return [];
    }
    const sorted = [...words].sort((a, b) => a.top - b.top || a.left - b.left);
    const yRows = [];
    for (const w of sorted) {
      const wH = Math.max(1, w.bottom - w.top);
      let matched = null;
      for (const row of yRows) {
        const overlap =
          Math.min(row.bottom, w.bottom) - Math.max(row.top, w.top);
        if (overlap >= Math.min(wH, row.height) * 0.4) {
          matched = row;
          break;
        }
      }
      if (matched) {
        matched.words.push(w);
        matched.top = Math.min(matched.top, w.top);
        matched.bottom = Math.max(matched.bottom, w.bottom);
        matched.height = Math.max(1, matched.bottom - matched.top);
      } else {
        yRows.push({
          top: w.top,
          bottom: w.bottom,
          height: wH,
          words: [w],
        });
      }
    }

    // Split horizontal line segments across multi-column gutters (e.g. ACM 2-column papers).
    const lines = [];
    for (const row of yRows) {
      row.words.sort((a, b) => a.left - b.left);
      let segWords = [row.words[0]];
      for (let i = 1; i < row.words.length; i += 1) {
        const prev = segWords[segWords.length - 1];
        const curr = row.words[i];
        const avgH = Math.max(8, (prev.height + curr.height) * 0.5);
        const colGutterThreshold = Math.max(20, avgH * 1.85);
        if (curr.left - prev.right > colGutterThreshold) {
          lines.push(buildPdfLineRecord(segWords));
          segWords = [curr];
        } else {
          segWords.push(curr);
        }
      }
      if (segWords.length) {
        lines.push(buildPdfLineRecord(segWords));
      }
    }
    return lines;
  }

  function buildPdfLineRecord(words) {
    let left = Infinity;
    let top = Infinity;
    let right = -Infinity;
    let bottom = -Infinity;
    const textParts = [];
    for (let i = 0; i < words.length; i += 1) {
      const w = words[i];
      if (w.left < left) left = w.left;
      if (w.top < top) top = w.top;
      if (w.right > right) right = w.right;
      if (w.bottom > bottom) bottom = w.bottom;
      const piece = `${w.word}${w.trailingPunct || ""}`;
      if (i > 0) {
        const prevWord = words[i - 1].word;
        const cjkJoin = CJK_RUN_RE.test(prevWord) && CJK_RUN_RE.test(w.word);
        textParts.push(cjkJoin ? piece : ` ${piece}`);
      } else {
        textParts.push(piece);
      }
    }
    const lastWord = words[words.length - 1];
    const text = textParts.join("").trim();
    return {
      words,
      text,
      left,
      top,
      right,
      bottom,
      width: Math.max(1, right - left),
      height: Math.max(1, bottom - top),
      trailingHyphen: Boolean(lastWord?.trailingHyphen),
    };
  }

  function clusterPdfWordsIntoParagraphs(rawWords, containerEl = null, verbatimLines = null) {
    const lines = groupPdfWordsIntoLines(rawWords);
    if (!lines.length) {
      return [];
    }

    if (Array.isArray(verbatimLines) && verbatimLines.length) {
      for (const line of lines) {
        let bestMatch = null;
        let bestScore = 0;
        for (const vLine of verbatimLines) {
          const text = String(vLine?.text || "").trim();
          if (!text) {
            continue;
          }
          const vOverlap =
            Math.min(line.bottom, vLine.bottom) - Math.max(line.top, vLine.top);
          const minH = Math.max(1, Math.min(line.height, vLine.height));
          if (vOverlap / minH < 0.35) {
            continue;
          }
          const hOverlap =
            Math.min(line.right, vLine.right) - Math.max(line.left, vLine.left);
          const minW = Math.max(1, Math.min(line.width, vLine.width));
          if (hOverlap / minW < 0.35) {
            continue;
          }
          const score = (vOverlap / minH) * (hOverlap / minW);
          if (score > bestScore) {
            bestScore = score;
            bestMatch = text;
          }
        }
        if (bestMatch) {
          line.text = bestMatch;
          line.trailingHyphen = /[A-Za-z\u00C0-\u024F0-9]-$/.test(bestMatch);
        }
      }
    }

    const sortedHeights = lines.map((l) => l.height).sort((a, b) => a - b);
    const medianHeight = sortedHeights[Math.floor(sortedHeights.length / 2)] || 12;

    lines.sort((a, b) => a.top - b.top || a.left - b.left);
    const paragraphs = [];

    for (const line of lines) {
      let bestPara = null;
      let bestScore = Infinity;

      for (let i = paragraphs.length - 1; i >= 0; i -= 1) {
        const para = paragraphs[i];
        const prev = para.lines[para.lines.length - 1];
        const vGap = line.top - prev.bottom;
        const maxH = Math.max(prev.height, line.height);
        const minH = Math.max(1, Math.min(prev.height, line.height));

        if (vGap < -4 || vGap > Math.max(10, maxH * 0.92)) {
          continue;
        }
        if (maxH / minH > 1.38) {
          continue;
        }

        const hOverlap =
          Math.min(para.colRight, line.right) - Math.max(para.colLeft, line.left);
        const minW = Math.max(1, Math.min(para.colRight - para.colLeft, line.width));
        const leftAligned =
          Math.abs(line.left - para.colLeft) <= Math.max(24, maxH * 2.2) &&
          line.left < para.colRight;
        if (hOverlap / minW < 0.35 && !leftAligned) {
          continue;
        }

        const prevEndedSentence = SENTENCE_END_RE.test(prev.text);
        const prevIsSectionHeading =
          para.lines.length === 1 &&
          prev.text.length <= 64 &&
          !prevEndedSentence &&
          (/^(?:ABSTRACT|INTRODUCTION|BACKGROUND|RELATED WORK|METHOD|METHODS|RESULTS|DISCUSSION|CONCLUSION|REFERENCES|ACKNOWLEDGMENTS?|\d+(?:\.\d+)*\s+[A-Z])/.test(
            prev.text,
          ) ||
            prev.height >= line.height * 1.1);
        const isIndentedStart =
          prevEndedSentence && line.left - para.colLeft >= maxH * 0.65;
        const prevShortLine =
          prevEndedSentence &&
          para.lines.length >= 2 &&
          para.colRight - prev.right >= maxH * 3.0;
        const isBullet = BULLET_START_RE.test(line.text);
        if (prevIsSectionHeading || isIndentedStart || prevShortLine || isBullet) {
          continue;
        }

        const score = vGap + Math.abs(line.left - para.colLeft) * 0.15;
        if (score < bestScore) {
          bestScore = score;
          bestPara = para;
        }
      }

      if (bestPara) {
        bestPara.lines.push(line);
        bestPara.colLeft = Math.min(bestPara.colLeft, line.left);
        bestPara.colRight = Math.max(bestPara.colRight, line.right);
      } else {
        paragraphs.push({
          lines: [line],
          colLeft: line.left,
          colRight: line.right,
        });
      }
    }

    // Order paragraphs in reading order (left column top-to-bottom, then right column).
    paragraphs.sort((a, b) => {
      const aTop = a.lines[0].top;
      const bTop = b.lines[0].top;
      const aBottom = a.lines[a.lines.length - 1].bottom;
      const bBottom = b.lines[b.lines.length - 1].bottom;
      const vOverlap = Math.min(aBottom, bBottom) - Math.max(aTop, bTop);
      if (vOverlap > 0 && (a.colRight < b.colLeft || b.colRight < a.colLeft)) {
        return a.colLeft - b.colLeft;
      }
      return aTop - bTop || a.colLeft - b.colLeft;
    });

    const entries = [];
    for (const para of paragraphs) {
      // Cross-line de-hyphenation (e.g. "knowl-" + "edge" -> "knowledge").
      const textParts = [];
      const allWords = [];

      for (let i = 0; i < para.lines.length; i += 1) {
        const line = para.lines[i];
        const prevLine = i > 0 ? para.lines[i - 1] : null;

        let lineText = line.text;
        if (
          prevLine?.trailingHyphen &&
          line.words.length > 0 &&
          /^[A-Za-z0-9\u00DF-\u024F]/.test(lineText)
        ) {
          const prevWordObj = prevLine.words[prevLine.words.length - 1];
          const currWordObj = line.words[0];
          const stripHyphen = LOWER_LATIN_START_RE.test(lineText);
          const prevBase = stripHyphen
            ? prevWordObj.word.replace(/-$/, "")
            : prevWordObj.word;
          const rejoined = `${prevBase}${currWordObj.word}`;
          prevWordObj.word = rejoined;
          currWordObj.word = rejoined;

          if (textParts.length) {
            if (stripHyphen) {
              textParts[textParts.length - 1] = textParts[textParts.length - 1].replace(
                /-$/,
                "",
              );
            }
            textParts[textParts.length - 1] += lineText;
          } else {
            textParts.push(lineText);
          }
        } else if (i > 0 && textParts.length) {
          const prevText = textParts[textParts.length - 1];
          const lastCh = prevText[prevText.length - 1] || "";
          const firstCh = lineText[0] || "";
          const cjkJoin = HAS_CJK_CHAR_RE.test(lastCh) && HAS_CJK_CHAR_RE.test(firstCh);
          textParts.push(cjkJoin ? lineText : ` ${lineText}`);
        } else {
          textParts.push(lineText);
        }

        for (const w of line.words) {
          allWords.push(w);
        }
      }

      const fullText = normalizeText(textParts.join(""));
      if (fullText.length < 4) {
        continue;
      }

      const lineBands = computeLineBands(allWords);
      const avgHeight =
        para.lines.reduce((acc, l) => acc + l.height, 0) / para.lines.length;
      const isHeading =
        avgHeight >= medianHeight * 1.18 ||
        (para.lines.length <= 2 &&
          fullText.length <= 90 &&
          /^(?:ABSTRACT|INTRODUCTION|BACKGROUND|RELATED WORK|METHOD|METHODS|RESULTS|DISCUSSION|CONCLUSION|REFERENCES|\d+(?:\.\d+)*\s+[A-Z])/.test(
            fullText,
          ));
      const headingLevel = avgHeight >= medianHeight * 1.45 ? 1 : isHeading ? 2 : 0;

      let minL = Infinity;
      let minT = Infinity;
      let maxR = -Infinity;
      let maxB = -Infinity;
      for (const band of lineBands) {
        if (band.left < minL) minL = band.left;
        if (band.top < minT) minT = band.top;
        if (band.right > maxR) maxR = band.right;
        if (band.bottom > maxB) maxB = band.bottom;
      }
      const pad = 2;
      const rect = {
        left: Math.max(0, minL - pad),
        top: minT - pad,
        right: maxR + pad,
        bottom: maxB + pad,
        width: Math.max(1, maxR - minL + pad * 2),
        height: Math.max(1, maxB - minT + pad * 2),
      };

      const entry = {
        el: containerEl,
        text: fullText,
        prevText: "",
        nextText: "",
        isHeading,
        headingLevel,
        rect,
        lineBands,
        words: allWords,
      };
      annotateEntrySentences(entry);
      entries.push(entry);
    }

    for (let i = 0; i < entries.length; i += 1) {
      entries[i].prevText = i > 0 ? entries[i - 1].text : "";
      entries[i].nextText = i + 1 < entries.length ? entries[i + 1].text : "";
    }
    return entries;
  }

  function isWithinStickyMargin(x, y, target) {
    if (!target) {
      return false;
    }
    const rects =
      target.mode === "sentence" && target.stickyRects?.length
        ? target.stickyRects
        : target.outlineRects?.length
          ? target.outlineRects
          : target.outlineRect
            ? [target.outlineRect]
            : [];
    if (!rects.length) {
      return false;
    }
    const marginX =
      target.mode === "paragraph" ? STICKY_PARA_MARGIN : STICKY_WORD_MARGIN_X;
    const marginY =
      target.mode === "paragraph" ? STICKY_PARA_MARGIN : STICKY_WORD_MARGIN_Y;
    return rects.some(
      (r) =>
        x >= r.left - marginX &&
        x <= r.right + marginX &&
        y >= r.top - marginY &&
        y <= r.bottom + marginY,
    );
  }

  function buildOcrEntriesForRect(
    ocrWords,
    imageWidth,
    imageHeight,
    elRect,
    containerEl = null,
    ocrLines = null,
  ) {
    if (
      !Array.isArray(ocrWords) ||
      !ocrWords.length ||
      !(imageWidth > 0) ||
      !(imageHeight > 0) ||
      !elRect ||
      !(elRect.width > 0) ||
      !(elRect.height > 0)
    ) {
      return [];
    }

    const mappedWords = [];
    for (const item of ocrWords) {
      const text = String(item?.text || "").trim();
      const bbox = item?.bbox;
      if (!text || !Array.isArray(bbox) || bbox.length < 4) {
        continue;
      }
      const x0 = Number(bbox[0]);
      const y0 = Number(bbox[1]);
      const x1 = Number(bbox[2]);
      const y1 = Number(bbox[3]);
      if (!Number.isFinite(x0) || !Number.isFinite(y0) || !Number.isFinite(x1) || !Number.isFinite(y1)) {
        continue;
      }
      const left = elRect.left + (x0 / imageWidth) * elRect.width;
      const top = elRect.top + (y0 / imageHeight) * elRect.height;
      const right = elRect.left + (x1 / imageWidth) * elRect.width;
      const bottom = elRect.top + (y1 / imageHeight) * elRect.height;
      const width = right - left;
      const height = bottom - top;
      if (width < 1 || height < 1) {
        continue;
      }
      mappedWords.push({
        word: text,
        left,
        top,
        right,
        bottom,
        width,
        height,
        hadTrailingSpace: true,
        trailingHyphen: false,
      });
    }

    if (!mappedWords.length) {
      return [];
    }
    let scaledLines = null;
    if (Array.isArray(ocrLines) && ocrLines.length) {
      scaledLines = [];
      for (const ln of ocrLines) {
        const text = String(ln?.text || "").trim();
        const bbox = ln?.bbox;
        if (!text || !Array.isArray(bbox) || bbox.length < 4) {
          continue;
        }
        const left = elRect.left + (Number(bbox[0]) / imageWidth) * elRect.width;
        const top = elRect.top + (Number(bbox[1]) / imageHeight) * elRect.height;
        const right = elRect.left + (Number(bbox[2]) / imageWidth) * elRect.width;
        const bottom = elRect.top + (Number(bbox[3]) / imageHeight) * elRect.height;
        if (right - left >= 1 && bottom - top >= 1) {
          scaledLines.push({
            text,
            left,
            top,
            right,
            bottom,
            width: right - left,
            height: bottom - top,
          });
        }
      }
    }
    return clusterPdfWordsIntoParagraphs(mappedWords, containerEl, scaledLines);
  }

  globalThis.__FUSIONPDF_WEB_CORE__ = {
    tokenizeTextSegment,
    splitSentencesWithSpans,
    annotateEntrySentences,
    computeLineBands,
    clusterPdfWordsIntoParagraphs,
    buildOcrEntriesForRect,
    hitTestHotzones,
    isWithinStickyMargin,
    WORD_HOVER_DWELL_MS,
    HOVER_DWELL_MS,
    EDGE_THICKNESS,
    EDGE_OUTSET,
    EDGE_INSET,
    STICKY_WORD_MARGIN_X,
    STICKY_WORD_MARGIN_Y,
    STICKY_PARA_MARGIN,
  };

  let settings = { ...DEFAULT_SETTINGS };
  let visibleEntries = [];
  let pageArticleSummary = "";
  let pageTitleCache = "";
  let scanRevision = 0;
  let scanScheduled = false;
  let scrollSettleTimer = null;
  let dwellTimer = null;
  let exitTimer = null;
  const observedShadowRoots = new WeakSet();
  let toastTimer = null;
  let activeTarget = null;
  let activeTargetKey = "";
  let activeRequestId = "";
  let pointerPos = { x: 0, y: 0 };
  let directAbortController = null;
  let swPort = null;
  const pendingPortRequests = new Map();
  const translationCache = new Map();

  // --- Shadow DOM Overlay Setup ---
  const OVERLAY_CSS = `
    :host {
      all: initial;
      position: fixed;
      inset: 0;
      width: 100vw;
      height: 100vh;
      pointer-events: none;
      z-index: 2147483646;
      font-family: "Roboto", -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
      --hotzone-blue-50: rgba(59, 130, 246, 0.5);
      --hotzone-sentence-50: rgba(14, 165, 233, 0.5);
      --hotzone-edge-blue-50: rgba(37, 99, 235, 0.5);
      --hotzone-active-outline: rgba(29, 78, 216, 0.95);
      --hotzone-sentence-outline: rgba(2, 132, 199, 0.95);
      --bubble-bg: #ece6f0;
      --bubble-fg: #1d1b20;
      --bubble-shadow: 0 4px 16px rgba(0, 0, 0, 0.16), 0 1px 4px rgba(0, 0, 0, 0.12);
      --bubble-font-size: 12px;
      --bubble-line-height: 18px;
      --loading-shape-fill: #6750a4;
      --toast-bg: #1d1b20;
      --toast-fg: #f3edf7;
    }

    @media (prefers-color-scheme: dark) {
      :host {
        --bubble-bg: #2b2930;
        --bubble-fg: #e6e1e5;
        --bubble-shadow: 0 6px 20px rgba(0, 0, 0, 0.45);
        --loading-shape-fill: #d0bcff;
        --toast-bg: #322f35;
        --toast-fg: #e6e1e5;
      }
    }

    .fp-root {
      position: fixed;
      inset: 0;
      pointer-events: none;
    }

    .fp-hotzone-layer {
      position: fixed;
      inset: 0;
      pointer-events: none;
      transition: opacity 120ms ease-out;
    }

    .fp-hotzone-layer[data-visible="false"] {
      opacity: 0;
    }

    .fp-para-svg {
      position: fixed;
      inset: 0;
      width: 100vw;
      height: 100vh;
      pointer-events: none;
      overflow: visible;
    }

    .fp-para-region {
      fill: var(--hotzone-edge-blue-50);
    }

    .fp-word-box {
      position: fixed;
      pointer-events: none;
      border-radius: 2px 2px 0 0;
      background: var(--hotzone-blue-50);
      box-shadow: inset 0 0 0 1px rgba(255, 255, 255, 0.55);
    }

    .fp-sentence-box {
      position: fixed;
      pointer-events: none;
      border-radius: 0 0 2px 2px;
      background: var(--hotzone-sentence-50);
      box-shadow: inset 0 -1px 0 rgba(2, 132, 199, 0.55);
    }

    .fp-active-outline {
      position: fixed;
      pointer-events: none;
      border: 1.5px solid var(--hotzone-active-outline);
      border-radius: 2px;
      box-sizing: border-box;
      opacity: 0;
      transition: opacity 80ms ease-out;
    }

    .fp-active-outline[data-mode="sentence"] {
      border-color: var(--hotzone-sentence-outline);
    }

    .fp-active-outline[data-multi="true"] {
      inset: 0;
      border: none;
    }

    .fp-active-outline-seg {
      position: fixed;
      pointer-events: none;
      border: 1.5px solid var(--hotzone-sentence-outline);
      border-radius: 2px;
      box-sizing: border-box;
    }

    .fp-active-outline[data-active="true"] {
      opacity: 1;
    }

    .fp-pointer-layer {
      position: fixed;
      top: 0;
      left: 0;
      pointer-events: none;
      z-index: 2;
    }

    .fp-loading {
      position: fixed;
      top: 0;
      left: 0;
      display: none;
      width: 47px;
      height: 66px;
      place-items: center;
      pointer-events: none;
      transform: translate(var(--fp-x, 0px), var(--fp-y, 0px));
    }

    .fp-loading-shape {
      display: block;
      width: 37px;
      height: 52px;
      overflow: visible;
      transform-origin: center;
      animation: fp-loading-indicator-morph 900ms cubic-bezier(0.2, 0, 0, 1) infinite;
    }

    .fp-loading-shape path {
      fill: var(--loading-shape-fill);
    }

    .fp-bubble {
      position: fixed;
      top: 0;
      left: 0;
      box-sizing: border-box;
      width: fit-content;
      max-width: min(446px, calc(100vw - 16px));
      padding: 14px 20px;
      border-radius: 22px;
      background: var(--bubble-bg);
      color: var(--bubble-fg);
      box-shadow: var(--bubble-shadow);
      opacity: 0;
      pointer-events: none;
      transform: translate(var(--fp-x, 0px), var(--fp-y, 0px));
      transition: opacity 90ms ease-out;
    }

    .fp-bubble[data-mode="word"] {
      width: fit-content;
      max-width: min(360px, calc(100vw - 16px));
      padding: 10px 16px;
      border-radius: 18px;
    }

    .fp-bubble[data-mode="sentence"] {
      width: fit-content;
      max-width: min(446px, calc(100vw - 16px));
      padding: 12px 18px;
      border-radius: 20px;
    }

    .fp-bubble p {
      margin: 0;
      font-size: var(--bubble-font-size);
      line-height: var(--bubble-line-height);
      letter-spacing: 0.4px;
      white-space: pre-wrap;
      overflow-wrap: anywhere;
    }

    .fp-bubble[data-mode="paragraph"][data-block-kind="heading"] p {
      font-size: calc(var(--bubble-font-size) + 3px);
      line-height: calc(var(--bubble-line-height) + 4px);
      font-weight: 600;
      letter-spacing: 0.2px;
    }

    .fp-bubble[data-mode="paragraph"][data-block-kind="heading"][data-heading-level="1"] p {
      font-size: calc(var(--bubble-font-size) + 5px);
      line-height: calc(var(--bubble-line-height) + 6px);
    }

    .fp-bubble[data-mode="paragraph"][data-block-kind="heading"][data-heading-level="2"] p {
      font-size: calc(var(--bubble-font-size) + 4px);
      line-height: calc(var(--bubble-line-height) + 5px);
    }

    .fp-root[data-state="loading"] .fp-loading {
      display: grid;
    }

    .fp-root[data-state="done"] .fp-bubble {
      opacity: 1;
    }

    .fp-toast {
      position: fixed;
      right: 18px;
      bottom: 18px;
      max-width: 300px;
      padding: 10px 14px;
      border-radius: 12px;
      background: var(--toast-bg);
      color: var(--toast-fg);
      box-shadow: var(--bubble-shadow);
      font-size: 13px;
      line-height: 18px;
      opacity: 0;
      transform: translateY(6px);
      transition: opacity 140ms ease-out, transform 140ms ease-out;
      pointer-events: none;
    }

    .fp-toast[data-open="true"] {
      opacity: 1;
      transform: translateY(0);
    }

    @keyframes fp-loading-indicator-morph {
      0% {
        opacity: 0.9;
        transform: rotate(0deg) scale(0.92);
      }
      50% {
        opacity: 1;
        transform: rotate(18deg) scale(1);
      }
      100% {
        opacity: 0.9;
        transform: rotate(36deg) scale(0.92);
      }
    }

    @media (prefers-reduced-motion: reduce) {
      .fp-loading-shape {
        animation: none;
      }
      .fp-hotzone-layer,
      .fp-active-outline,
      .fp-bubble,
      .fp-toast {
        transition: none;
      }
    }
  `;

  const host = document.createElement("fusionpdf-web-overlay");
  host.setAttribute("data-fusionpdf-overlay", "true");
  const shadow = host.attachShadow({ mode: "open" });

  if ("adoptedStyleSheets" in shadow && typeof CSSStyleSheet === "function") {
    const sheet = new CSSStyleSheet();
    sheet.replaceSync(OVERLAY_CSS);
    shadow.adoptedStyleSheets = [sheet];
  } else {
    const styleEl = document.createElement("style");
    styleEl.textContent = OVERLAY_CSS;
    shadow.append(styleEl);
  }

  const template = document.createElement("template");
  template.innerHTML = `
    <div class="fp-root" data-state="">
      <div class="fp-hotzone-layer" data-visible="true"></div>
      <div class="fp-active-outline" data-active="false"></div>
      <div class="fp-pointer-layer">
        <div class="fp-loading" aria-hidden="true">
          <svg class="fp-loading-shape" viewBox="0 0 121.917 121.917" preserveAspectRatio="xMidYMid meet" fill="none" xmlns="http://www.w3.org/2000/svg">
            <path d="M49.1167 11.5616C49.7047 11.0816 49.9988 10.8416 50.2672 10.6389C56.5915 5.8648 65.3251 5.8648 71.6495 10.6389C71.9179 10.8416 72.2119 11.0816 72.8 11.5616C73.0625 11.7759 73.1938 11.8831 73.3236 11.9851C76.2999 14.3235 79.9489 15.6486 83.7354 15.766C83.9005 15.7712 84.0701 15.7733 84.4093 15.7775C85.169 15.7869 85.5489 15.7916 85.8851 15.8085C93.8055 16.2073 100.496 21.8084 102.265 29.5216C102.34 29.849 102.411 30.2214 102.552 30.9663C102.615 31.2988 102.646 31.4651 102.68 31.6264C103.453 35.3265 105.395 38.6819 108.22 41.2002C108.343 41.3101 108.472 41.4204 108.729 41.6412C109.305 42.1356 109.593 42.3829 109.839 42.6114C115.65 47.9965 117.167 56.578 113.552 63.6211C113.399 63.92 113.213 64.2506 112.841 64.9118C112.676 65.207 112.593 65.3545 112.514 65.4998C110.723 68.8302 110.049 72.6458 110.59 76.3867C110.614 76.5498 110.641 76.7168 110.696 77.0508C110.819 77.799 110.88 78.173 110.922 78.5063C111.904 86.358 107.537 93.9043 100.231 96.9819C99.9206 97.1125 99.5652 97.2465 98.8545 97.5146C98.5372 97.6343 98.3786 97.6942 98.2252 97.7554C94.7073 99.1578 91.7326 101.648 89.7374 104.861C89.6504 105.001 89.5638 105.147 89.3905 105.438C89.0025 106.09 88.8085 106.415 88.6257 106.697C84.3193 113.342 76.1124 116.322 68.5329 113.994C68.2112 113.895 67.8526 113.77 67.1355 113.52C66.8153 113.408 66.6553 113.352 66.4983 113.3C62.9 112.119 59.0167 112.119 55.4183 113.3C55.2614 113.352 55.1013 113.408 54.7812 113.52C54.064 113.77 53.7054 113.895 53.3837 113.994C45.8043 116.322 37.5973 113.342 33.291 106.697C33.1082 106.415 32.9142 106.09 32.5261 105.438C32.3529 105.147 32.2663 105.001 32.1793 104.861C30.1841 101.648 27.2093 99.1578 23.6915 97.7554C23.5381 97.6942 23.3794 97.6343 23.0622 97.5146C22.3515 97.2465 21.9961 97.1125 21.686 96.9819C14.3799 93.9043 10.0131 86.358 10.9949 78.5063C11.0366 78.173 11.0979 77.799 11.2205 77.0508C11.2752 76.7168 11.3026 76.5499 11.3262 76.3867C11.8678 72.6458 11.1935 68.8302 9.40222 65.4998C9.32409 65.3545 9.24113 65.2069 9.0752 64.9118C8.7035 64.2506 8.51765 63.92 8.36425 63.6211C4.75015 56.578 6.26673 47.9965 12.0772 42.6114C12.3239 42.3829 12.6118 42.1356 13.1878 41.6412C13.4449 41.4204 13.5734 41.3101 13.6966 41.2002C16.5216 38.6819 18.4632 35.3265 19.2366 31.6265C19.2704 31.4651 19.3019 31.2988 19.3649 30.9663C19.5062 30.2214 19.5768 29.849 19.6519 29.5216C21.4208 21.8084 28.1112 16.2073 36.0316 15.8085C36.3678 15.7916 36.7477 15.7869 37.5074 15.7775C37.8466 15.7733 38.0161 15.7712 38.1813 15.766C41.9678 15.6486 45.6168 14.3235 48.5931 11.9851C48.7229 11.8831 48.8541 11.7759 49.1167 11.5616Z" />
          </svg>
        </div>
        <aside class="fp-bubble" role="tooltip" aria-live="polite"><p></p></aside>
      </div>
      <div class="fp-toast" role="status" aria-live="polite" data-open="false"></div>
    </div>
  `;
  shadow.append(template.content.cloneNode(true));

  const rootEl = shadow.querySelector(".fp-root");
  const hotzoneLayer = shadow.querySelector(".fp-hotzone-layer");
  const activeOutlineEl = shadow.querySelector(".fp-active-outline");
  const loadingEl = shadow.querySelector(".fp-loading");
  const bubbleEl = shadow.querySelector(".fp-bubble");
  const bubbleTextEl = bubbleEl.querySelector("p");
  const toastEl = shadow.querySelector(".fp-toast");

  function ensureHostMounted() {
    if (!host.isConnected && document.documentElement) {
      document.documentElement.append(host);
    }
  }

  function showToast(message, durationMs = 2400) {
    if (!message) {
      return;
    }
    ensureHostMounted();
    window.clearTimeout(toastTimer);
    toastEl.textContent = message;
    toastEl.dataset.open = "true";
    toastTimer = window.setTimeout(() => {
      toastEl.dataset.open = "false";
    }, durationMs);
  }

  function applySettingsToUi() {
    const fontSize = [12, 14, 16, 18].includes(Number(settings.fontSize))
      ? Number(settings.fontSize)
      : 12;
    host.style.setProperty("--bubble-font-size", `${fontSize}px`);
    host.style.setProperty("--bubble-line-height", `${fontSize + 6}px`);
    hotzoneLayer.dataset.visible =
      settings.enabled && settings.showHotzones ? "true" : "false";

    if (!settings.enabled) {
      endHoverInteraction();
      visibleEntries = [];
      hotzoneLayer.replaceChildren();
    } else {
      scheduleViewportScan();
    }
  }

  const STARTED_IN_EXTENSION =
    typeof chrome !== "undefined" && Boolean(chrome.runtime?.id);

  function isExtensionRuntime() {
    return (
      typeof chrome !== "undefined" &&
      Boolean(chrome.runtime?.id && chrome.runtime?.connect)
    );
  }

  function isExtensionContextInvalidated() {
    return STARTED_IN_EXTENSION && !isExtensionRuntime();
  }

  async function loadInitialSettings() {
    if (typeof chrome !== "undefined" && chrome.storage?.local?.get) {
      try {
        const stored = await chrome.storage.local.get(Object.values(STORAGE_KEYS));
        settings = {
          enabled:
            stored[STORAGE_KEYS.enabled] !== undefined
              ? Boolean(stored[STORAGE_KEYS.enabled])
              : DEFAULT_SETTINGS.enabled,
          showHotzones:
            stored[STORAGE_KEYS.showHotzones] !== undefined
              ? Boolean(stored[STORAGE_KEYS.showHotzones])
              : DEFAULT_SETTINGS.showHotzones,
          imageOcr:
            stored[STORAGE_KEYS.imageOcr] !== undefined
              ? Boolean(stored[STORAGE_KEYS.imageOcr])
              : DEFAULT_SETTINGS.imageOcr,
          targetLanguage:
            stored[STORAGE_KEYS.targetLanguage] || DEFAULT_SETTINGS.targetLanguage,
          fontSize:
            stored[STORAGE_KEYS.fontSize] || DEFAULT_SETTINGS.fontSize,
          apiBaseUrl:
            stored[STORAGE_KEYS.apiBaseUrl] || DEFAULT_SETTINGS.apiBaseUrl,
        };
      } catch {
        settings = { ...DEFAULT_SETTINGS };
      }
    } else if (globalThis.FUSIONPDF_WEB_CONFIG) {
      settings = { ...DEFAULT_SETTINGS, ...globalThis.FUSIONPDF_WEB_CONFIG };
    }
    applySettingsToUi();
  }

  // --- DOM & Open Shadow DOM Discovery ---
  function collectSearchRoots() {
    const roots = [document];
    const queue = document.body ? [document.body] : [];
    let visited = 0;
    while (queue.length && visited < 2500) {
      const node = queue.shift();
      visited += 1;
      if (!(node instanceof Element)) {
        continue;
      }
      if (node === host || node.getAttribute("data-fusionpdf-overlay") === "true") {
        continue;
      }
      if (node.shadowRoot) {
        roots.push(node.shadowRoot);
        if (!observedShadowRoots.has(node.shadowRoot)) {
          observedShadowRoots.add(node.shadowRoot);
          mutationObserver.observe(node.shadowRoot, {
            childList: true,
            subtree: true,
          });
        }
        for (const child of node.shadowRoot.children) {
          queue.push(child);
        }
      }
      for (const child of node.children) {
        queue.push(child);
      }
    }
    return roots;
  }

  function isElementInViewport(el, { allowZeroOpacity = false } = {}) {
    if (!el || !el.isConnected) {
      return false;
    }
    if (el.closest("[data-fusionpdf-overlay='true']")) {
      return false;
    }
    const style = window.getComputedStyle(el);
    if (
      style.display === "none" ||
      style.visibility === "hidden" ||
      (!allowZeroOpacity && Number(style.opacity) === 0)
    ) {
      return false;
    }
    const rect = el.getBoundingClientRect();
    if (rect.width < 24 || rect.height < 12) {
      return false;
    }
    if (
      rect.bottom < -140 ||
      rect.top > window.innerHeight + 140 ||
      rect.right < 0 ||
      rect.left > window.innerWidth
    ) {
      return false;
    }
    return true;
  }

  function findVisiblePdfTextLayers(roots) {
    const layers = [];
    const seen = new Set();

    // Strategy A: Explicit PDF.js / ReadCube / ePDF text layer containers.
    for (const root of roots) {
      const candidates = root.querySelectorAll(PDF_TEXT_LAYER_SELECTOR);
      for (const el of candidates) {
        if (seen.has(el) || !isElementInViewport(el, { allowZeroOpacity: true })) {
          continue;
        }
        if (normalizeText(el.textContent).length < 16) {
          continue;
        }
        seen.add(el);
        layers.push(el);
      }
    }
    if (layers.length) {
      return layers;
    }

    // Strategy B: Generic heuristic for obfuscated ePDF viewers (e.g. ReadCube / Atypon)
    // where each page renders a large <canvas> alongside positioned text <span>/<div> nodes.
    for (const root of roots) {
      const canvases = root.querySelectorAll("canvas");
      for (const canvas of canvases) {
        const cRect = canvas.getBoundingClientRect();
        if (
          cRect.width < 220 ||
          cRect.height < 220 ||
          cRect.bottom < -140 ||
          cRect.top > window.innerHeight + 140
        ) {
          continue;
        }
        let container = canvas.parentElement;
        for (let depth = 0; depth < 3 && container; depth += 1) {
          if (seen.has(container)) {
            break;
          }
          const spans = container.querySelectorAll("span, div");
          let positionedTextCount = 0;
          for (const sp of spans) {
            if (sp.children.length > 0) {
              continue;
            }
            const t = sp.textContent?.trim();
            if (!t) {
              continue;
            }
            const pos = window.getComputedStyle(sp).position;
            if (pos === "absolute" || pos === "relative") {
              positionedTextCount += 1;
              if (positionedTextCount >= 8) {
                break;
              }
            }
          }
          if (positionedTextCount >= 8) {
            seen.add(container);
            layers.push(container);
            break;
          }
          container = container.parentElement;
        }
      }
    }
    return layers;
  }

  function extractPdfLayerWordBoxes(layerEl) {
    const words = [];
    const range = document.createRange();
    const walker = document.createTreeWalker(layerEl, NodeFilter.SHOW_TEXT);
    let node;

    while ((node = walker.nextNode())) {
      const parent = node.parentElement;
      if (!parent || parent.closest(SKIP_TEXT_PARENT_SELECTOR)) {
        continue;
      }
      const pStyle = window.getComputedStyle(parent);
      if (pStyle.display === "none" || pStyle.visibility === "hidden") {
        continue;
      }
      const rawValue = node.nodeValue;
      if (!rawValue || !rawValue.trim()) {
        continue;
      }
      const trimmedEnd = rawValue.trimEnd();
      const tokens = tokenizeTextSegment(rawValue);
      for (let tIdx = 0; tIdx < tokens.length; tIdx += 1) {
        const tok = tokens[tIdx];
        const nextChar = rawValue[tok.end] || "";
        const isLastInNode = tIdx === tokens.length - 1;
        const trailingHyphen =
          isLastInNode &&
          (tok.text.endsWith("-") ||
            (nextChar === "-" && tok.end + 1 >= trimmedEnd.length));
        const trailingPunctMatch = rawValue.slice(tok.end).match(/^([.,;:!?。！？，；：]+)/);
        const trailingPunct = trailingPunctMatch ? trailingPunctMatch[1] : "";
        const hadTrailingSpace = /\s/.test(nextChar);

        try {
          range.setStart(node, tok.start);
          range.setEnd(node, tok.end);
          const rects = range.getClientRects();
          for (const r of rects) {
            if (
              r.width < 1.5 ||
              r.height < 4 ||
              r.bottom < -120 ||
              r.top > window.innerHeight + 120 ||
              r.right < 0 ||
              r.left > window.innerWidth
            ) {
              continue;
            }
            words.push({
              word: tok.text,
              left: r.left,
              top: r.top,
              right: r.right,
              bottom: r.bottom,
              width: r.width,
              height: r.height,
              trailingHyphen,
              trailingPunct,
              hadTrailingSpace,
            });
          }
        } catch {
          // Ignore detached or mutated text node offsets.
        }
      }
    }
    range.detach?.();
    return words;
  }

  // --- Standard HTML DOM Scanning (Zero-Mutation Range.getClientRects) ---
  function isVisibleElement(el) {
    if (!el || !el.isConnected) {
      return false;
    }
    if (el.closest("[data-fusionpdf-overlay='true']")) {
      return false;
    }
    if (el.closest(EXCLUDED_ANCESTOR_SELECTOR)) {
      return false;
    }
    return isElementInViewport(el, { allowZeroOpacity: false });
  }

  function hasMeaningfulChildBlock(el) {
    const tag = el.tagName;
    if (tag === "P" || tag === "H1" || tag === "H2" || tag === "H3" || tag === "H4" || tag === "H5" || tag === "H6") {
      return false;
    }
    const children = el.querySelectorAll(CHILD_BLOCK_SELECTOR);
    for (const child of children) {
      if (child === el) {
        continue;
      }
      if (normalizeText(child.textContent).length >= 16) {
        return true;
      }
    }
    return false;
  }

  function collectParagraphElements(roots) {
    const allReadable = [];
    const seen = new Set();

    for (const root of roots) {
      const raw = root.querySelectorAll(BLOCK_SELECTOR);
      for (const el of raw) {
        if (seen.has(el) || el.closest(EXCLUDED_ANCESTOR_SELECTOR)) {
          continue;
        }
        if (hasMeaningfulChildBlock(el)) {
          continue;
        }
        const text = normalizeText(el.innerText || el.textContent);
        const isHeading = /^H[1-6]$/.test(el.tagName);
        if (text.length < (isHeading ? 4 : 12)) {
          continue;
        }
        if (!HAS_ALPHA_RE.test(text) && !CJK_RUN_RE.test(text)) {
          continue;
        }
        seen.add(el);
        allReadable.push({ el, text });
      }
    }
    return allReadable;
  }

  function refreshPageMeta(allReadable) {
    const h1 = document.querySelector("main h1, article h1, h1");
    const h1Text = h1 ? normalizeText(h1.textContent) : "";
    const docTitle = normalizeText(document.title);
    if (h1Text && docTitle && !docTitle.toLowerCase().includes(h1Text.toLowerCase())) {
      pageTitleCache = `${h1Text} - ${docTitle}`.slice(0, 200);
    } else {
      pageTitleCache = (h1Text || docTitle).slice(0, 200);
    }

    const metaDesc =
      document.querySelector('meta[name="description"]')?.getAttribute("content") ||
      document.querySelector('meta[property="og:description"]')?.getAttribute("content") ||
      "";
    const leadParts = [];
    if (metaDesc.trim()) {
      leadParts.push(normalizeText(metaDesc));
    }
    for (const item of allReadable) {
      if (item.text.length >= 40) {
        leadParts.push(item.text);
        if (leadParts.join(" ").length >= 300) {
          break;
        }
      }
    }
    pageArticleSummary = leadParts.join(" ").slice(0, 420);
  }

  function extractWordBoxesForElement(el) {
    const words = [];
    const range = document.createRange();
    const walker = document.createTreeWalker(el, NodeFilter.SHOW_TEXT);
    let node;

    while ((node = walker.nextNode())) {
      const parent = node.parentElement;
      if (!parent || parent.closest(SKIP_TEXT_PARENT_SELECTOR)) {
        continue;
      }
      const rawValue = node.nodeValue;
      if (!rawValue || !rawValue.trim()) {
        continue;
      }
      const tokens = tokenizeTextSegment(rawValue);
      for (const tok of tokens) {
        try {
          range.setStart(node, tok.start);
          range.setEnd(node, tok.end);
          const rects = range.getClientRects();
          for (const r of rects) {
            if (r.width < 2 || r.height < 4) {
              continue;
            }
            words.push({
              word: tok.text,
              left: r.left,
              top: r.top,
              right: r.right,
              bottom: r.bottom,
              width: r.width,
              height: r.height,
            });
          }
        } catch {
          // Ignore detached or mutated text node offsets.
        }
      }
    }
    range.detach?.();
    return words;
  }

  function tightBoundingRect(el, words) {
    const elRect = el.getBoundingClientRect();
    if (!words.length) {
      return {
        left: elRect.left,
        top: elRect.top,
        right: elRect.right,
        bottom: elRect.bottom,
        width: elRect.width,
        height: elRect.height,
      };
    }
    let minL = Infinity;
    let minT = Infinity;
    let maxR = -Infinity;
    let maxB = -Infinity;
    for (const w of words) {
      if (w.left < minL) minL = w.left;
      if (w.top < minT) minT = w.top;
      if (w.right > maxR) maxR = w.right;
      const wMaxB = w.sentenceZone ? Math.max(w.bottom, w.sentenceZone.bottom) : w.bottom;
      if (wMaxB > maxB) maxB = wMaxB;
    }
    const pad = 2;
    const left = Math.max(0, minL - pad);
    const top = minT - pad;
    const right = Math.min(window.innerWidth, maxR + pad);
    const bottom = maxB + pad;
    return {
      left,
      top,
      right,
      bottom,
      width: Math.max(1, right - left),
      height: Math.max(1, bottom - top),
    };
  }

  const SVG_NS = "http://www.w3.org/2000/svg";

  function buildParagraphCutoutPath(rect, lineBands) {
    const ox = rect.left - EDGE_OUTSET;
    const oy = rect.top - EDGE_OUTSET;
    const ow = rect.width + EDGE_OUTSET * 2;
    const oh = rect.height + EDGE_OUTSET * 2;
    const parts = [
      `M${ox.toFixed(1)},${oy.toFixed(1)}h${ow.toFixed(1)}v${oh.toFixed(1)}h${(-ow).toFixed(1)}Z`,
    ];
    for (const band of lineBands) {
      parts.push(
        `M${band.left.toFixed(1)},${band.top.toFixed(1)}h${band.width.toFixed(1)}v${band.height.toFixed(1)}h${(-band.width).toFixed(1)}Z`,
      );
    }
    return parts.join(" ");
  }

  function appendEntryOverlay(fragment, paraSvg, entry) {
    // Single evenodd path cuts out each full text-line band so inter-word gaps
    // stay completely clean (no hotzone between words) and words have zero double-alpha.
    const path = document.createElementNS(SVG_NS, "path");
    path.setAttribute("class", "fp-para-region");
    path.setAttribute("fill-rule", "evenodd");
    path.setAttribute("d", buildParagraphCutoutPath(entry.rect, entry.lineBands));
    paraSvg.append(path);
    for (const w of entry.words) {
      const wEl = document.createElement("div");
      wEl.className = "fp-word-box";
      wEl.style.left = `${w.left}px`;
      wEl.style.top = `${w.top}px`;
      wEl.style.width = `${w.width}px`;
      wEl.style.height = `${w.height}px`;
      fragment.append(wEl);
      if (w.sentenceZone) {
        const sEl = document.createElement("div");
        sEl.className = "fp-sentence-box";
        sEl.style.left = `${w.sentenceZone.left}px`;
        sEl.style.top = `${w.sentenceZone.top}px`;
        sEl.style.width = `${w.sentenceZone.width}px`;
        sEl.style.height = `${w.sentenceZone.height}px`;
        fragment.append(sEl);
      }
    }
  }

  async function scanViewportAndRender() {
    scanScheduled = false;
    if (!settings.enabled) {
      return;
    }
    if (window.innerWidth < 180 || window.innerHeight < 120) {
      visibleEntries = [];
      hotzoneLayer.replaceChildren();
      return;
    }
    ensureHostMounted();
    const myRevision = ++scanRevision;

    const roots = collectSearchRoots();
    const pdfLayers = findVisiblePdfTextLayers(roots);
    const nextEntries = [];
    const fragment = document.createDocumentFragment();
    const paraSvg = document.createElementNS(SVG_NS, "svg");
    paraSvg.setAttribute("class", "fp-para-svg");
    paraSvg.setAttribute("aria-hidden", "true");
    fragment.append(paraSvg);

    if (pdfLayers.length > 0) {
      // Web PDF / ePDF viewer mode (ACM ReadCube, Wiley/Nature ePDF, PDF.js, etc.):
      // spatially cluster positioned spans into two-column-aware paragraphs.
      for (let i = 0; i < pdfLayers.length; i += 1) {
        if (myRevision !== scanRevision) {
          return;
        }
        const layerEl = pdfLayers[i];
        await new Promise((resolve) => {
          window.requestAnimationFrame(() => {
            if (myRevision !== scanRevision || !layerEl.isConnected) {
              resolve();
              return;
            }
            const rawWords = extractPdfLayerWordBoxes(layerEl);
            const clustered = clusterPdfWordsIntoParagraphs(rawWords, layerEl);
            for (const entry of clustered) {
              if (nextEntries.length >= MAX_VISIBLE_PARAGRAPHS) {
                break;
              }
              nextEntries.push(entry);
              appendEntryOverlay(fragment, paraSvg, entry);
            }
            resolve();
          });
        });
        if (globalThis.scheduler?.yield) {
          await globalThis.scheduler.yield();
        }
      }

      if (myRevision !== scanRevision) {
        return;
      }
      // Refresh paper context from clustered text when iframe title/meta is generic.
      const headingEntry = nextEntries.find((e) => e.isHeading && e.text.length >= 10);
      const docTitle = normalizeText(document.title);
      if (headingEntry && (!docTitle || /readcube|epdf|pdf\.js|viewer/i.test(docTitle))) {
        pageTitleCache = headingEntry.text.slice(0, 200);
      } else {
        pageTitleCache = (docTitle || headingEntry?.text || "").slice(0, 200);
      }
      pageArticleSummary = nextEntries
        .filter((e) => e.text.length >= 30)
        .slice(0, 3)
        .map((e) => e.text)
        .join(" ")
        .slice(0, 420);

      appendCachedOcrEntries(nextEntries, fragment, paraSvg);
      visibleEntries = nextEntries;
      hotzoneLayer.replaceChildren(fragment);
      return;
    }

    const allReadable = collectParagraphElements(roots);
    refreshPageMeta(allReadable);

    const visibleItems = [];
    for (let i = 0; i < allReadable.length; i += 1) {
      if (isVisibleElement(allReadable[i].el)) {
        visibleItems.push({
          index: i,
          el: allReadable[i].el,
          text: allReadable[i].text,
          prevText: i > 0 ? allReadable[i - 1].text : "",
          nextText: i + 1 < allReadable.length ? allReadable[i + 1].text : "",
        });
        if (visibleItems.length >= MAX_VISIBLE_PARAGRAPHS) {
          break;
        }
      }
    }

    for (let start = 0; start < visibleItems.length; start += SCAN_BATCH_SIZE) {
      if (myRevision !== scanRevision) {
        return;
      }
      const batch = visibleItems.slice(start, start + SCAN_BATCH_SIZE);
      await new Promise((resolve) => {
        window.requestAnimationFrame(() => {
          if (myRevision !== scanRevision) {
            resolve();
            return;
          }
          for (const item of batch) {
            if (!item.el.isConnected) {
              continue;
            }
            const words = extractWordBoxesForElement(item.el);
            if (!words.length) {
              continue;
            }
            const lineBands = computeLineBands(words);
            const rect = tightBoundingRect(item.el, words);
            const headingMatch = /^H([1-6])$/.exec(item.el.tagName || "");
            const entry = {
              el: item.el,
              text: item.text,
              prevText: item.prevText,
              nextText: item.nextText,
              isHeading: Boolean(headingMatch),
              headingLevel: headingMatch ? Number(headingMatch[1]) : 0,
              rect,
              lineBands,
              words,
            };
            annotateEntrySentences(entry);
            nextEntries.push(entry);
            appendEntryOverlay(fragment, paraSvg, entry);
          }
          resolve();
        });
      });
      if (globalThis.scheduler?.yield) {
        await globalThis.scheduler.yield();
      }
    }

    if (myRevision !== scanRevision) {
      return;
    }
    appendCachedOcrEntries(nextEntries, fragment, paraSvg);
    visibleEntries = nextEntries;
    hotzoneLayer.replaceChildren(fragment);
  }

  const MIN_OCR_DISPLAY_WIDTH = 120;
  const MIN_OCR_DISPLAY_HEIGHT = 40;
  const MIN_OCR_DISPLAY_AREA = 7200;
  const MIN_OCR_NATURAL_WIDTH = 80;
  const MIN_OCR_NATURAL_HEIGHT = 36;
  const IMAGE_OCR_DWELL_MS = 500;
  const imageOcrCache = new WeakMap();
  const ocrTrackedElements = new Set();
  let imageOcrDwellTimer = null;
  let pendingImageOcrTarget = null;
  let lastContextTargetEl = null;
  let lastContextClientPos = { x: 0, y: 0 };
  let lastPointerPos = { x: 0, y: 0, active: false };

  function imageCacheIdentity(el) {
    if (!el) {
      return "";
    }
    const tag = String(el.tagName || "").toUpperCase();
    if (tag === "IMG") {
      return `img:${el.currentSrc || el.src || ""}:${el.naturalWidth}x${el.naturalHeight}`;
    }
    if (tag === "CANVAS") {
      return `canvas:${el.width}x${el.height}`;
    }
    return tag;
  }

  function appendCachedOcrEntries(nextEntries, fragment, paraSvg) {
    for (const el of Array.from(ocrTrackedElements)) {
      if (!el?.isConnected) {
        ocrTrackedElements.delete(el);
        continue;
      }
      const record = imageOcrCache.get(el);
      if (!record || record.status !== "done" || !record.words?.length) {
        continue;
      }
      if (!isElementInViewport(el)) {
        continue;
      }
      const rect = el.getBoundingClientRect();
      if (rect.width < 16 || rect.height < 16) {
        continue;
      }
      const entries = buildOcrEntriesForRect(
        record.words,
        record.imageWidth,
        record.imageHeight,
        rect,
        el,
        record.lines,
      );
      for (const entry of entries) {
        if (nextEntries.length >= MAX_VISIBLE_PARAGRAPHS) {
          return;
        }
        nextEntries.push(entry);
        appendEntryOverlay(fragment, paraSvg, entry);
      }
    }
  }

  function isOcrEligibleElement(el) {
    if (!el || typeof el.tagName !== "string") {
      return false;
    }
    if (el.closest?.("[data-fusionpdf-overlay='true']")) {
      return false;
    }
    const tag = el.tagName.toUpperCase();
    if (tag !== "IMG" && tag !== "CANVAS") {
      return false;
    }
    if (!isElementInViewport(el)) {
      return false;
    }
    const rect = el.getBoundingClientRect();
    if (
      rect.width < MIN_OCR_DISPLAY_WIDTH ||
      rect.height < MIN_OCR_DISPLAY_HEIGHT ||
      rect.width * rect.height < MIN_OCR_DISPLAY_AREA
    ) {
      return false;
    }
    if (tag === "IMG") {
      if (
        !el.complete ||
        !(el.naturalWidth >= MIN_OCR_NATURAL_WIDTH) ||
        !(el.naturalHeight >= MIN_OCR_NATURAL_HEIGHT)
      ) {
        return false;
      }
    }
    return true;
  }

  function findOcrCandidateAtPoint(x, y) {
    if (typeof document.elementsFromPoint !== "function") {
      return null;
    }
    const stack = document.elementsFromPoint(x, y);
    for (const el of stack) {
      if (isOcrEligibleElement(el)) {
        return el;
      }
    }
    return null;
  }

  function extractImagePayloadForOcr(el) {
    const tag = String(el?.tagName || "").toUpperCase();
    if (tag === "CANVAS") {
      try {
        return { image_base64: el.toDataURL("image/png") };
      } catch {
        return null;
      }
    }
    if (tag === "IMG") {
      try {
        const natW = el.naturalWidth || 0;
        const natH = el.naturalHeight || 0;
        if (natW > 0 && natH > 0) {
          const maxSide = Math.max(natW, natH);
          const scale = maxSide > 2000 ? 2000 / maxSide : 1;
          const canvas = document.createElement("canvas");
          canvas.width = Math.max(2, Math.round(natW * scale));
          canvas.height = Math.max(2, Math.round(natH * scale));
          const ctx = canvas.getContext("2d");
          if (ctx) {
            ctx.drawImage(el, 0, 0, canvas.width, canvas.height);
            return { image_base64: canvas.toDataURL("image/png") };
          }
        }
      } catch {
        // Cross-origin tainted canvas: fall back to public image_url below.
      }
      const src = String(el.currentSrc || el.src || "").trim();
      if (/^https?:\/\//i.test(src)) {
        return { image_url: src };
      }
    }
    return null;
  }

  function clearImageOcrDwell() {
    window.clearTimeout(imageOcrDwellTimer);
    imageOcrDwellTimer = null;
    pendingImageOcrTarget = null;
  }

  function scheduleViewportScan() {
    if (!settings.enabled || scanScheduled) {
      return;
    }
    scanScheduled = true;
    window.requestAnimationFrame(() => {
      void scanViewportAndRender();
    });
  }

  // --- Floating Bubble Positioning & Interaction ---
  function positionFloatingOverlay(x, y) {
    pointerPos = { x, y };
    const pad = 8;
    const offset = 14;
    const isDone = rootEl.dataset.state === "done";
    const activeBox = isDone ? bubbleEl : loadingEl;
    const width = activeBox.offsetWidth || (isDone ? 180 : 47);
    const height = activeBox.offsetHeight || (isDone ? 44 : 66);

    let left = x + offset;
    let top = y + offset;
    if (left + width > window.innerWidth - pad) {
      left = window.innerWidth - width - pad;
    }
    if (top + height > window.innerHeight - pad) {
      top = y - height - offset;
    }

    rootEl.style.setProperty("--fp-x", `${Math.max(pad, left)}px`);
    rootEl.style.setProperty("--fp-y", `${Math.max(pad, top)}px`);
  }

  function setOverlayState(state) {
    rootEl.dataset.state = state;
    if (state === "loading" || state === "done") {
      window.requestAnimationFrame(() => {
        positionFloatingOverlay(pointerPos.x, pointerPos.y);
      });
    }
  }

  function updateActiveOutline(rectsOrRect, mode = "") {
    const rects = Array.isArray(rectsOrRect)
      ? rectsOrRect.filter(Boolean)
      : rectsOrRect
        ? [rectsOrRect]
        : [];
    if (!rects.length) {
      activeOutlineEl.dataset.active = "false";
      activeOutlineEl.dataset.multi = "false";
      delete activeOutlineEl.dataset.mode;
      activeOutlineEl.replaceChildren();
      return;
    }
    if (mode) {
      activeOutlineEl.dataset.mode = mode;
    } else {
      delete activeOutlineEl.dataset.mode;
    }
    if (rects.length === 1) {
      const rect = rects[0];
      activeOutlineEl.dataset.multi = "false";
      activeOutlineEl.replaceChildren();
      activeOutlineEl.style.left = `${rect.left}px`;
      activeOutlineEl.style.top = `${rect.top}px`;
      activeOutlineEl.style.width = `${Math.max(1, rect.right - rect.left)}px`;
      activeOutlineEl.style.height = `${Math.max(1, rect.bottom - rect.top)}px`;
      activeOutlineEl.dataset.active = "true";
      return;
    }
    activeOutlineEl.dataset.multi = "true";
    activeOutlineEl.style.left = "0px";
    activeOutlineEl.style.top = "0px";
    activeOutlineEl.style.width = "100vw";
    activeOutlineEl.style.height = "100vh";
    const frag = document.createDocumentFragment();
    for (const r of rects) {
      const seg = document.createElement("div");
      seg.className = "fp-active-outline-seg";
      seg.style.left = `${r.left}px`;
      seg.style.top = `${r.top}px`;
      seg.style.width = `${Math.max(1, r.right - r.left)}px`;
      seg.style.height = `${Math.max(1, r.bottom - r.top)}px`;
      frag.append(seg);
    }
    activeOutlineEl.replaceChildren(frag);
    activeOutlineEl.dataset.active = "true";
  }

  // --- Backend Transport (Service Worker Port in Extension / Direct Fetch in Local Demo) ---
  const REQUEST_TIMEOUT_MS = 20000;

  function ensureServiceWorkerPort() {
    if (swPort) {
      return swPort;
    }
    swPort = chrome.runtime.connect({ name: "fusionpdf-web-translate" });
    swPort.onMessage.addListener((msg) => {
      if (!msg?.requestId) {
        return;
      }
      const pending = pendingPortRequests.get(msg.requestId);
      if (!pending) {
        return;
      }
      pendingPortRequests.delete(msg.requestId);
      window.clearTimeout(pending.timeoutId);
      if (msg.ok) {
        pending.resolve(msg.ocr !== undefined ? msg.ocr : msg.text);
      } else {
        const err = new Error(msg.message || "Translation failed.");
        err.code = msg.code || "internal_error";
        pending.reject(err);
      }
    });
    swPort.onDisconnect.addListener(() => {
      swPort = null;
      for (const [, pending] of pendingPortRequests) {
        window.clearTimeout(pending.timeoutId);
        const err = new Error("Extension background disconnected.");
        err.code = "port_disconnected";
        pending.reject(err);
      }
      pendingPortRequests.clear();
    });
    return swPort;
  }

  function abortActiveTransport() {
    if (activeRequestId && swPort) {
      try {
        swPort.postMessage({ type: "ABORT", requestId: activeRequestId });
      } catch {
        // Ignore disconnected port.
      }
      const pending = pendingPortRequests.get(activeRequestId);
      if (pending) {
        pendingPortRequests.delete(activeRequestId);
        window.clearTimeout(pending.timeoutId);
        const err = new Error("Cancelled");
        err.code = "request_aborted";
        pending.reject(err);
      }
    }
    if (directAbortController) {
      directAbortController.abort();
      directAbortController = null;
    }
    activeRequestId = "";
  }

  function sendViaServiceWorkerPort(payload, requestId, messageType = "TRANSLATE", timeoutMs = REQUEST_TIMEOUT_MS) {
    const port = ensureServiceWorkerPort();
    return new Promise((resolve, reject) => {
      const timeoutId = window.setTimeout(() => {
        if (!pendingPortRequests.has(requestId)) {
          return;
        }
        pendingPortRequests.delete(requestId);
        try {
          port.postMessage({ type: "ABORT", requestId });
        } catch {
          // Ignore disconnected port.
        }
        const err = new Error(
          messageType === "OCR" ? "Image OCR timed out." : "Translation timed out.",
        );
        err.code = "provider_timeout";
        reject(err);
      }, timeoutMs);

      pendingPortRequests.set(requestId, { resolve, reject, timeoutId });
      try {
        port.postMessage({ type: messageType, requestId, payload });
      } catch (err) {
        pendingPortRequests.delete(requestId);
        window.clearTimeout(timeoutId);
        swPort = null;
        const disconnectErr = new Error(err?.message || "Extension background disconnected.");
        disconnectErr.code = "port_disconnected";
        reject(disconnectErr);
      }
    });
  }

  async function requestWebOcr(payload) {
    if (isExtensionContextInvalidated()) {
      const err = new Error("FusionPDF 扩展已更新，请刷新当前网页。");
      err.code = "extension_reloaded";
      throw err;
    }

    const reqId = `ocr-${Date.now()}-${Math.random().toString(16).slice(2, 8)}`;
    if (isExtensionRuntime()) {
      for (let attempt = 0; attempt < 2; attempt += 1) {
        try {
          return await sendViaServiceWorkerPort(payload, reqId, "OCR", 30000);
        } catch (err) {
          if (
            err?.code === "port_disconnected" &&
            attempt === 0 &&
            isExtensionRuntime()
          ) {
            swPort = null;
            continue;
          }
          if (isExtensionContextInvalidated()) {
            const reloadErr = new Error("FusionPDF 扩展已更新，请刷新当前网页。");
            reloadErr.code = "extension_reloaded";
            throw reloadErr;
          }
          throw err;
        }
      }
    }

    const base = String(settings.apiBaseUrl || DEFAULT_SETTINGS.apiBaseUrl).replace(
      /\/+$/,
      "",
    );
    const response = await fetch(`${base}/web/ocr`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
    const data = await response.json().catch(() => null);
    if (!response.ok) {
      const apiErr = new Error(
        data?.error?.message || `Image OCR failed (HTTP ${response.status}).`,
      );
      apiErr.code = data?.error?.code || "internal_error";
      throw apiErr;
    }
    return data;
  }

  async function runImageOcrForElement(
    el,
    payload,
    { force = false, showResultToast = false } = {},
  ) {
    if (!el || !el.isConnected || !payload) {
      return;
    }
    const key = imageCacheIdentity(el);
    const existing = imageOcrCache.get(el);
    if (!force && existing && existing.key === key) {
      if (existing.status === "pending" || existing.status === "done" || existing.status === "empty") {
        return;
      }
    }

    imageOcrCache.set(el, { status: "pending", key });
    try {
      const result = await requestWebOcr(payload);
      if (!el.isConnected) {
        return;
      }
      const words = Array.isArray(result?.words) ? result.words : [];
      if (!words.length) {
        imageOcrCache.set(el, { status: "empty", key });
        if (showResultToast) {
          showToast("未在图片中识别到文字", 2200);
        }
        return;
      }
      imageOcrCache.set(el, {
        status: "done",
        key,
        imageWidth: Number(result.image_width) || 1,
        imageHeight: Number(result.image_height) || 1,
        words,
        lines: Array.isArray(result.lines) ? result.lines : [],
        text: String(result.text || ""),
      });
      ocrTrackedElements.add(el);
      if (settings.enabled) {
        await scanViewportAndRender();
        if (lastPointerPos.active && !activeTarget) {
          const immediateHit = hitTestHotzones(
            lastPointerPos.x,
            lastPointerPos.y,
            visibleEntries,
          );
          if (immediateHit) {
            scheduleHoverTranslation(
              immediateHit,
              lastPointerPos.x,
              lastPointerPos.y,
            );
          }
        }
      } else {
        scheduleViewportScan();
      }
      if (showResultToast) {
        showToast(`已识别 ${words.length} 处文字，可悬停翻译`, 2400);
      }
    } catch (err) {
      imageOcrCache.set(el, { status: "error", key });
      if (showResultToast) {
        if (err?.code === "backend_unreachable") {
          showToast("FusionPDF 本地后端未启动（127.0.0.1:18100）", 3000);
        } else {
          showToast(err?.message || "图片 OCR 识别失败", 2800);
        }
      }
    }
  }

  async function requestWebTranslation(payload, requestId) {
    if (isExtensionContextInvalidated()) {
      const err = new Error("FusionPDF 扩展已更新，请刷新当前网页。");
      err.code = "extension_reloaded";
      throw err;
    }

    if (isExtensionRuntime()) {
      for (let attempt = 0; attempt < 2; attempt += 1) {
        try {
          return await sendViaServiceWorkerPort(payload, requestId);
        } catch (err) {
          if (
            err?.code === "port_disconnected" &&
            attempt === 0 &&
            activeRequestId === requestId &&
            isExtensionRuntime()
          ) {
            // Chrome MV3 recycled the idle Service Worker; reconnect once automatically.
            swPort = null;
            continue;
          }
          if (isExtensionContextInvalidated()) {
            const reloadErr = new Error("FusionPDF 扩展已更新，请刷新当前网页。");
            reloadErr.code = "extension_reloaded";
            throw reloadErr;
          }
          throw err;
        }
      }
    }

    directAbortController = new AbortController();
    const signal = directAbortController.signal;
    let timedOut = false;
    const timeoutId = window.setTimeout(() => {
      timedOut = true;
      directAbortController?.abort();
    }, REQUEST_TIMEOUT_MS);
    const base = String(settings.apiBaseUrl || DEFAULT_SETTINGS.apiBaseUrl).replace(
      /\/+$/,
      "",
    );
    let response;
    try {
      response = await fetch(`${base}/web/translations`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
        signal,
      });
    } catch (err) {
      if (timedOut) {
        const timeoutErr = new Error("Translation timed out.");
        timeoutErr.code = "provider_timeout";
        throw timeoutErr;
      }
      if (err?.name === "AbortError") {
        const abortErr = new Error("Cancelled");
        abortErr.code = "request_aborted";
        throw abortErr;
      }
      const netErr = new Error(
        "Cannot reach local FusionPDF backend (127.0.0.1:18100).",
      );
      netErr.code = "backend_unreachable";
      throw netErr;
    } finally {
      window.clearTimeout(timeoutId);
    }

    const data = await response.json().catch(() => null);
    if (!response.ok) {
      const apiErr = new Error(
        data?.error?.message || `Translation failed (HTTP ${response.status}).`,
      );
      apiErr.code = data?.error?.code || "internal_error";
      throw apiErr;
    }
    return data?.text || "";
  }

  function applyBubbleMeta(hit) {
    bubbleEl.dataset.mode = hit.mode;
    if (hit.mode === "paragraph" && hit.entry?.isHeading) {
      bubbleEl.dataset.blockKind = "heading";
      bubbleEl.dataset.headingLevel = String(hit.entry.headingLevel || 3);
    } else {
      bubbleEl.dataset.blockKind = "body";
      delete bubbleEl.dataset.headingLevel;
    }
  }

  function endHoverInteraction() {
    window.clearTimeout(dwellTimer);
    dwellTimer = null;
    window.clearTimeout(exitTimer);
    abortActiveTransport();
    activeTarget = null;
    activeTargetKey = "";
    updateActiveOutline(null);
    delete bubbleEl.dataset.mode;
    delete bubbleEl.dataset.blockKind;
    delete bubbleEl.dataset.headingLevel;
    setOverlayState("");
  }

  function scheduleHoverTranslation(hit, clientX, clientY) {
    window.clearTimeout(dwellTimer);
    dwellTimer = null;
    window.clearTimeout(exitTimer);
    abortActiveTransport();

    const nextLogicalKey = targetIdentityKey(hit);
    activeTarget = hit;
    activeTargetKey = nextLogicalKey;
    pointerPos = { x: clientX, y: clientY };
    updateActiveOutline(hit.outlineRects || hit.outlineRect, hit.mode);
    delete bubbleEl.dataset.mode;
    delete bubbleEl.dataset.blockKind;
    delete bubbleEl.dataset.headingLevel;
    setOverlayState("");

    const dwellMs = hit.mode === "word" ? WORD_HOVER_DWELL_MS : HOVER_DWELL_MS;
    if (dwellMs <= 0) {
      void triggerHoverTranslation(hit, clientX, clientY);
      return;
    }

    dwellTimer = window.setTimeout(() => {
      dwellTimer = null;
      if (activeTargetKey !== nextLogicalKey || !settings.enabled) {
        return;
      }
      void triggerHoverTranslation(hit, pointerPos.x, pointerPos.y);
    }, dwellMs);
  }

  function targetIdentityKey(hit) {
    if (!hit) {
      return "";
    }
    if (hit.mode === "word") {
      return `p${hit.paragraphIndex}:w${hit.wordIndex}:${hit.word}`;
    }
    if (hit.mode === "sentence") {
      return `p${hit.paragraphIndex}:s${hit.sentenceIndex}`;
    }
    return `p${hit.paragraphIndex}:paragraph`;
  }

  function cacheKeyForHit(hit) {
    const lang = settings.targetLanguage || DEFAULT_SETTINGS.targetLanguage;
    if (hit.mode === "sentence") {
      return `${lang}\0sentence\0${hit.sentenceText || ""}\0${hit.entry.text}`;
    }
    return `${lang}\0${hit.mode}\0${hit.word}\0${hit.entry.text}`;
  }

  async function triggerHoverTranslation(hit, clientX, clientY) {
    window.clearTimeout(exitTimer);
    const nextLogicalKey = targetIdentityKey(hit);
    activeTarget = hit;
    activeTargetKey = nextLogicalKey;
    updateActiveOutline(hit.outlineRects || hit.outlineRect, hit.mode);

    const cKey = cacheKeyForHit(hit);
    const cached = translationCache.get(cKey);
    if (cached !== undefined) {
      abortActiveTransport();
      applyBubbleMeta(hit);
      bubbleTextEl.textContent = cached;
      positionFloatingOverlay(clientX, clientY);
      setOverlayState("done");
      return;
    }

    abortActiveTransport();
    const reqId = `req-${Date.now()}-${Math.random().toString(36).slice(2, 8)}`;
    activeRequestId = reqId;
    positionFloatingOverlay(clientX, clientY);
    setOverlayState("loading");

    const payload = {
      text:
        hit.mode === "word"
          ? hit.word
          : hit.mode === "sentence"
            ? hit.sentenceText || hit.entry.text
            : hit.entry.text,
      target_language: settings.targetLanguage || DEFAULT_SETTINGS.targetLanguage,
      source_language: "auto",
      mode: hit.mode,
      word: hit.mode === "word" || hit.mode === "sentence" ? hit.word : null,
      page_url: window.location.href,
      page_title: pageTitleCache || document.title || "",
      article_summary: pageArticleSummary,
      paragraph_text: hit.entry.text,
      prev_paragraph: hit.entry.prevText,
      next_paragraph: hit.entry.nextText,
    };

    try {
      const translatedText = (await requestWebTranslation(payload, reqId)).trim();
      if (translatedText) {
        translationCache.set(cKey, translatedText);
        if (translationCache.size > 400) {
          const oldest = translationCache.keys().next().value;
          translationCache.delete(oldest);
        }
      }
      if (activeRequestId !== reqId || activeTargetKey !== nextLogicalKey) {
        return;
      }
      // Show ONLY target-language translated text (no source word prefix).
      applyBubbleMeta(hit);
      bubbleTextEl.textContent = translatedText || "No translation returned.";
      setOverlayState("done");
    } catch (err) {
      if (activeRequestId !== reqId) {
        return;
      }
      if (err?.code === "request_aborted") {
        setOverlayState("");
        return;
      }
      if (err?.code === "extension_reloaded") {
        showToast("FusionPDF 扩展已更新，请刷新当前网页", 3200);
        setOverlayState("");
        return;
      }
      if (err?.code === "backend_unreachable") {
        showToast("FusionPDF 本地后端未启动（127.0.0.1:18100）", 3200);
        setOverlayState("");
        return;
      }
      bubbleEl.dataset.mode = "paragraph";
      bubbleEl.dataset.blockKind = "body";
      delete bubbleEl.dataset.headingLevel;
      bubbleTextEl.textContent = err?.message || "Translation failed.";
      setOverlayState("done");
    }
  }

  // --- Event Listeners (Passive & Non-Blocking) ---
  document.addEventListener(
    "contextmenu",
    (event) => {
      lastContextTargetEl = event.target instanceof Element ? event.target : null;
      lastContextClientPos = { x: event.clientX, y: event.clientY };
    },
    { passive: true, capture: true },
  );

  document.addEventListener(
    "pointermove",
    (event) => {
      lastPointerPos = { x: event.clientX, y: event.clientY, active: true };
      if (!settings.enabled || (!visibleEntries.length && !settings.imageOcr)) {
        return;
      }
      if (event.buttons !== 0) {
        clearImageOcrDwell();
        if (activeTarget) {
          endHoverInteraction();
        }
        return;
      }

      const hit = hitTestHotzones(event.clientX, event.clientY, visibleEntries);
      if (!hit) {
        if (settings.imageOcr) {
          const imgCandidate = findOcrCandidateAtPoint(event.clientX, event.clientY);
          if (imgCandidate) {
            const candidateKey = imageCacheIdentity(imgCandidate);
            const cached = imageOcrCache.get(imgCandidate);
            if (!cached || cached.key !== candidateKey || cached.status === "error") {
              if (pendingImageOcrTarget !== imgCandidate) {
                clearImageOcrDwell();
                pendingImageOcrTarget = imgCandidate;
                imageOcrDwellTimer = window.setTimeout(() => {
                  const target = pendingImageOcrTarget;
                  imageOcrDwellTimer = null;
                  pendingImageOcrTarget = null;
                  if (!target || !settings.enabled || !settings.imageOcr) {
                    return;
                  }
                  const payload = extractImagePayloadForOcr(target);
                  if (payload) {
                    void runImageOcrForElement(target, payload);
                  }
                }, IMAGE_OCR_DWELL_MS);
              }
            }
          } else {
            clearImageOcrDwell();
          }
        } else {
          clearImageOcrDwell();
        }

        if (activeTarget) {
          const isTranslationEngaged =
            rootEl.dataset.state === "loading" || rootEl.dataset.state === "done";
          if (
            isTranslationEngaged &&
            isWithinStickyMargin(event.clientX, event.clientY, activeTarget)
          ) {
            // Stay locked on an already-active translation across inter-word white gaps / outer margin
            // and keep tracking the cursor smoothly until entering the next hotzone.
            window.clearTimeout(exitTimer);
            positionFloatingOverlay(event.clientX, event.clientY);
            return;
          }
          window.clearTimeout(dwellTimer);
          dwellTimer = null;
          window.clearTimeout(exitTimer);
          exitTimer = window.setTimeout(() => {
            endHoverInteraction();
          }, isTranslationEngaged ? EXIT_GRACE_MS : 0);
        }
        return;
      }

      clearImageOcrDwell();
      window.clearTimeout(exitTimer);
      const nextKey = targetIdentityKey(hit);
      if (nextKey === activeTargetKey) {
        positionFloatingOverlay(event.clientX, event.clientY);
        return;
      }
      scheduleHoverTranslation(hit, event.clientX, event.clientY);
    },
    { passive: true },
  );

  document.addEventListener(
    "pointerleave",
    () => {
      lastPointerPos.active = false;
      clearImageOcrDwell();
      if (activeTarget) {
        endHoverInteraction();
      }
    },
    { passive: true },
  );

  document.addEventListener("keydown", (event) => {
    if (event.key === "Escape" && (activeTarget || rootEl.dataset.state)) {
      endHoverInteraction();
    }
  });

  window.addEventListener(
    "scroll",
    () => {
      lastPointerPos.active = false;
      clearImageOcrDwell();
      if (activeTarget) {
        endHoverInteraction();
      }
      scheduleViewportScan();
      // Catch asynchronously rendered virtualized PDF.js / ReadCube pages after scroll settles.
      window.clearTimeout(scrollSettleTimer);
      scrollSettleTimer = window.setTimeout(() => {
        scheduleViewportScan();
      }, 220);
    },
    { passive: true, capture: true },
  );

  window.addEventListener(
    "resize",
    () => {
      if (activeTarget) {
        endHoverInteraction();
      }
      scheduleViewportScan();
    },
    { passive: true },
  );

  const mutationObserver = new MutationObserver((mutations) => {
    if (!settings.enabled) {
      return;
    }
    const meaningful = mutations.some(
      (m) =>
        !(m.target instanceof Element) ||
        !m.target.closest("[data-fusionpdf-overlay='true']"),
    );
    if (meaningful) {
      scheduleViewportScan();
    }
  });

  if (document.body) {
    mutationObserver.observe(document.body, {
      childList: true,
      subtree: true,
    });
  }

  // --- Chrome Storage & Extension Messaging Sync ---
  if (typeof chrome !== "undefined" && chrome.storage?.onChanged) {
    chrome.storage.onChanged.addListener((changes, areaName) => {
      if (areaName !== "local") {
        return;
      }
      let languageChanged = false;
      if (STORAGE_KEYS.enabled in changes) {
        settings.enabled = Boolean(changes[STORAGE_KEYS.enabled].newValue);
      }
      if (STORAGE_KEYS.showHotzones in changes) {
        settings.showHotzones = Boolean(changes[STORAGE_KEYS.showHotzones].newValue);
      }
      if (STORAGE_KEYS.imageOcr in changes) {
        settings.imageOcr = Boolean(changes[STORAGE_KEYS.imageOcr].newValue);
      }
      if (STORAGE_KEYS.targetLanguage in changes) {
        settings.targetLanguage =
          changes[STORAGE_KEYS.targetLanguage].newValue ||
          DEFAULT_SETTINGS.targetLanguage;
        languageChanged = true;
      }
      if (STORAGE_KEYS.fontSize in changes) {
        settings.fontSize =
          changes[STORAGE_KEYS.fontSize].newValue || DEFAULT_SETTINGS.fontSize;
      }
      if (STORAGE_KEYS.apiBaseUrl in changes) {
        settings.apiBaseUrl =
          changes[STORAGE_KEYS.apiBaseUrl].newValue || DEFAULT_SETTINGS.apiBaseUrl;
      }
      if (languageChanged) {
        translationCache.clear();
        endHoverInteraction();
      }
      applySettingsToUi();
    });
  }

  if (typeof chrome !== "undefined" && chrome.runtime?.onMessage) {
    chrome.runtime.onMessage.addListener((message, _sender, sendResponse) => {
      if (message?.type === "FUSIONPDF_TOAST" && message.text) {
        showToast(message.text);
        sendResponse({ ok: true });
        return false;
      }
      if (message?.type === "FUSIONPDF_RESCAN") {
        scheduleViewportScan();
        sendResponse({ ok: true });
        return false;
      }
      if (message?.type === "FUSIONPDF_OCR_CONTEXT_TARGET") {
        let targetEl = null;
        if (lastContextTargetEl?.isConnected) {
          const tag = String(lastContextTargetEl.tagName || "").toUpperCase();
          if (tag === "IMG" || tag === "CANVAS") {
            targetEl = lastContextTargetEl;
          }
        }
        if (!targetEl && message.srcUrl) {
          const imgs = document.querySelectorAll("img");
          for (const img of imgs) {
            if (img.currentSrc === message.srcUrl || img.src === message.srcUrl) {
              targetEl = img;
              break;
            }
          }
        }
        if (!targetEl) {
          targetEl = findOcrCandidateAtPoint(
            lastContextClientPos.x,
            lastContextClientPos.y,
          );
        }
        if (!targetEl) {
          showToast("请右键点击网页上的图片后再执行 OCR", 2400);
          sendResponse({ ok: false });
          return false;
        }
        let payload = null;
        if (window === window.top && message.screenshotDataUrl) {
          const rect = targetEl.getBoundingClientRect();
          const dpr = window.devicePixelRatio || 1;
          const vx = Math.max(0, rect.left);
          const vy = Math.max(0, rect.top);
          const vw = Math.max(0, Math.min(window.innerWidth, rect.right) - vx);
          const vh = Math.max(0, Math.min(window.innerHeight, rect.bottom) - vy);
          if (vw >= 8 && vh >= 8) {
            payload = {
              image_base64: message.screenshotDataUrl,
              crop: {
                x: vx * dpr,
                y: vy * dpr,
                width: vw * dpr,
                height: vh * dpr,
              },
            };
          }
        }
        if (!payload) {
          payload = extractImagePayloadForOcr(targetEl);
        }
        if (!payload) {
          showToast("无法获取该图片的图像数据", 2400);
          sendResponse({ ok: false });
          return false;
        }
        showToast("正在识别图片文字…", 1800);
        void runImageOcrForElement(targetEl, payload, {
          force: true,
          showResultToast: true,
        });
        sendResponse({ ok: true });
        return false;
      }
      return false;
    });
  }

  ensureHostMounted();
  void loadInitialSettings();
})();
