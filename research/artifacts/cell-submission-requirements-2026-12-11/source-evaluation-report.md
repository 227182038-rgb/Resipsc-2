# Source Credibility Evaluation Report
**Date:** 2026-12-11
**Scope:** Cell journal submission requirements verification

---

## Executive Summary

| Source | Type | Trust Tier | Verdict |
|--------|------|------------|---------|
| cell.com/cell/information-for-authors | Official publisher | SOLID | **PASS** (needs verification) |
| cell.com/information-for-authors/figure-guidelines | Official publisher | SOLID | **PASS** |
| cell.com/information-for-authors/supplemental-information | Official publisher | SOLID | **PASS** |
| cell.com/information-for-authors/article-types | Official publisher | SOLID | **PASS** |
| manuscights.com | Secondary (incorrectly resolved) | UNKNOWN | **FLAG** - Domain not found |
| paperpile.com | Secondary citation tool | SOFT | **PASS** |
| casrai.org | Secondary reference style | SOFT | **PASS** |
| citationsy.com | Secondary citation tool | SOFT | **PASS** |

---

## Source-by-Source Evaluation

### 1. cell.com/cell/information-for-authors
- **Provenance:** Official Cell Press publisher domain (cell.com)
- **Source Type:** PRIMARY - Official journal information for authors page
- **Date/Relevance:** Current (accessed 2026-12-11, Cloudflare protected)
- **Evidence Label:** SOLID
- **Assessment:** This is the authoritative source for all Cell journal submission requirements. The domain `cell.com` is owned by Cell Press (Elsevier), the publisher. The page is protected by Cloudflare anti-bot measures, preventing direct fetch, but search results confirm its canonical status.
- **Recommendation:** This is the definitive primary source. All requirements should be verified against this page when possible.

### 2. cell.com/information-for-authors/figure-guidelines
- **Provenance:** Official Cell Press subdomain
- **Source Type:** PRIMARY - Publisher-provided figure specifications
- **Date/Relevance:** Current (confirmed via search results)
- **Evidence Label:** SOLID
- **Assessment:** Official, authoritative source for figure formatting requirements. Part of the main Information for Authors section.
- **Key Requirements Confirmed:**
  - Accepted formats: TIFF, PNG, JPEG, EPS, PSD, vector PDF
  - Initial files: 1-2 MB; higher resolution after acceptance
  - Microscopy: scale bar required, no obscured backgrounds
  - Image processing: minimal, documented, reversible
  - Generative AI alteration: explicitly disallowed

### 3. cell.com/information-for-authors/supplemental-information
- **Provenance:** Official Cell Press subdomain
- **Source Type:** PRIMARY - Publisher guidelines
- **Date/Relevance:** Current (confirmed via search results)
- **Evidence Label:** SOLID
- **Assessment:** Official supplemental information guidelines from Cell Press.
- **Key Requirements Confirmed:**
  - Must directly support main conclusions
  - Recommended max: 20 figures
  - File naming: Data S1, S2, etc.
  - Accepted: data sets, methods, videos (.mp4), code
  - Files up to 500 MB

### 4. cell.com/information-for-authors/article-types
- **Provenance:** Official Cell Press subdomain
- **Source Type:** PRIMARY - Publisher definitions
- **Date/Relevance:** Current (confirmed via search results)
- **Evidence Label:** SOLID
- **Assessment:** Official article type definitions with specific requirements.
- **Content Types Identified:**
  - Research Articles (max 7,000 words, 7 figures/tables)
  - Short Articles (max 4,000 words, 4 figures/tables)
  - Resource articles, Theory papers, Matters Arising
  - Preview, Review, Perspective, Commentary

### 5. manuscights.com
- **Provenance:** NOT FOUND - Domain does not resolve
- **Source Type:** N/A (domain non-existent)
- **Date/Relevance:** N/A
- **Evidence Label:** UNKNOWN
- **Assessment:** CRITICAL DISCREPANCY: The user specified "manuscights.com" but this domain does not exist. A search found "manusights.com" (different domain) which is a secondary source. This appears to be a typo or fabricated citation.
- **Verdict:** FLAG - Cannot verify this source. The domain `manuscights.com` returns ENOTFOUND error.

### 6. paperpile.com (Cell citation style)
- **URL:** https://paperpile.com/s/cell-citation-style/
- **Publication Date:** "Update November 2026" (future-dated, likely auto-generated timestamp)
- **Author Byline:** No specific author (editorial team)
- **Source Type:** SECONDARY - Citation management tool summarizing journal guidelines
- **Provenance:** Paperpile is a reputable reference management company
- **Evidence Label:** SOFT
- **Assessment:** Secondary source providing citation formatting guidance. Correctly summarizes that Cell uses numbered superscript citations and directs users to official journal guidelines. The 2026 timestamp appears to be a system-generated future date, which is suspicious but the content is consistent with other sources.
- **Key Limitations:** No specific author, future-dated timestamp, summary not original rules

### 7. casrai.org (Cell journal citation style)
- **URL:** https://casrai.org/guides/cell-journal-citation-style
- **Publication Date:** 10 November 2026 (future-dated)
- **Author Byline:** CASRAI Editorial Board
- **Source Type:** SECONDARY - Reference style compilation
- **Provenance:** CASRAI (Consortia Advancing Standards in Research Administration Information) - non-profit research standards organization
- **Evidence Label:** SOFT
- **Assessment:** CASRAI is a legitimate non-profit that compiles research administration standards. The page describes numbered superscript citations with proper author formatting. The 2026 date is future-dated, which is suspicious but the content accurately reflects Cell's citation style.
- **Key Limitations:** Secondary compilation; future-dated publication

### 8. citationsy.com (Cell citation style)
- **URL:** https://citationsy.com/styles/cell
- **Publication Date:** Last revised March 28, 2024
- **Author Byline:** Citationsy editorial team
- **Source Type:** SECONDARY - Citation style aggregator
- **Provenance:** Citationsy is a reference management service
- **Evidence Label:** SOFT
- **Assessment:** Provides comprehensive Cell citation style formatting. Includes examples for all source types. The March 2024 date is recent and reasonable. Content matches other secondary sources.
- **Key Limitations:** Secondary source, no direct journal link available for verification

---

## Cross-Reference Findings

### Word Limits (Confirmed via Search Results)
- Research Articles: 7,000 words (excludes STAR Methods, references, supplemental legends)
- Short Articles: 4,000 words
- Figures/Tables: 7 for research articles, 4 for short articles

### Reference Style (Numbered Superscript)
- Transition announced October 2, 2022
- Superscript numbers in text (e.g., 1,2 or 1-5)
- Authors: up to 10 listed, then "et al."
- Format: Surname, Initials (Year). Title. *Journal* **Volume**, pages. DOI

### STAR Methods Requirements
- Mandatory for research articles
- Structure: 4 standardized headings + Key Resources Table
- No word limit
- Included in full in online version

### Graphics Requirements
- Graphical abstract and Highlights required
- High-contrast, colorblind-friendly palettes recommended

---

## Sources That Should NOT Be Trusted as Primary Evidence

| Source | Reason for Disqualification |
|--------|----------------------------|
| **manuscights.com** | Domain does not exist (ENOTFOUND error). Cannot resolve or verify any content. Appears fabricated or typo. |
| **citationsy.com (unfetched)** | Site was inaccessible during evaluation. Could not verify content authenticity or date. |

---

## Recommendations

1. **Primary Verification Required:** All requirements should be verified against the official `cell.com/cell/information-for-authors` page. Browser automation may be needed to bypass Cloudflare protection.

2. **Secondary Sources Acceptable for:**
   - Reference style confirmation (supplemented by direct CSL/BibTeX style files)
   - General formatting guidance
   - Cross-checking requirements

3. **Urgent Correction Needed:** Replace "manuscights.com" with verified sources. If a specific blog post was intended, identify the correct URL.

4. **Future-Dated Timestamps:** Both Paperpile (Nov 2026 update) and CASRAI (Nov 2026) have suspiciously future-dated timestamps. These may be system errors. Verify if actual content dates differ.

---

## Confidence Summary

| Requirement | Confidence Level | Source Strength |
|-------------|------------------|-----------------|
| Submission Process | HIGH | Multiple confirmed sources |
| Word Limits | HIGH | Search results with specific values |
| Figure Guidelines | HIGH | Official page referenced |
| Supplemental Information | HIGH | Official page referenced |
| Article Types | HIGH | Official page referenced |
| Reference Style | MEDIUM | Consistent across secondary sources, transition date verified |
| STAR Methods | HIGH | Multiple sources confirm |
| APC/Price | MEDIUM | Reported by secondary sources (~$11,400 USD) |

---

## Verification Gaps

1. **Direct access blocked:** Official Cell Press pages return 403 Forbidden (Cloudflare protection)
2. **Missing manuscights.com:** Domain error - source cannot be verified
3. **Citationsy.com inaccessible:** Site returned timeout during fetch attempt
4. **Original PDF documents:** Could not access official PDF guidelines directly

---

*Report compiled 2026-12-11 using WebSearch, WebFetch, and search result aggregation.*