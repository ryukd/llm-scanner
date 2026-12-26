"""Detection and decoding of invisible Unicode smuggling, bidi overrides, and homoglyph spoofing."""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass


BIDI_CONTROLS = {
    0x061C,  # ARABIC LETTER MARK
    0x200E,  # LEFT-TO-RIGHT MARK
    0x200F,  # RIGHT-TO-LEFT MARK
    0x202A,  # LRE
    0x202B,  # RLE
    0x202C,  # PDF
    0x202D,  # LRO
    0x202E,  # RLO (Trojan Source)
    0x2066,  # LRI
    0x2067,  # RLI
    0x2068,  # FSI
    0x2069,  # PDI
}

ZERO_WIDTH_AND_INVISIBLE = {
    0x200B,  # ZERO WIDTH SPACE
    0x200C,  # ZERO WIDTH NON-JOINER
    0x200D,  # ZERO WIDTH JOINER
    0x2060,  # WORD JOINER
    0x2061,  # FUNCTION APPLICATION (Sneaky Bits)
    0x2062,  # INVISIBLE TIMES
    0x2063,  # INVISIBLE SEPARATOR
    0x2064,  # INVISIBLE PLUS
    0xFEFF,  # BOM / ZERO WIDTH NO-BREAK SPACE (suspicious mid-string)
    0x180E,  # MONGOLIAN VOWEL SEPARATOR
    0x034F,  # COMBINING GRAPHEME JOINER
    0x115F,  # HANGUL CHOSEONG FILLER
    0x1160,  # HANGUL JUNGSEONG FILLER
    0x3164,  # HANGUL FILLER
    0xFFA0,  # HALFWIDTH HANGUL FILLER
}

# Common Cyrillic / Greek / Latin-extended confusables mapped to ASCII skeleton
CONFUSABLE_MAP: dict[str, str] = {
    # Cyrillic lowercase & uppercase lookalikes
    "\u0430": "a", "\u0410": "A",
    "\u0432": "b", "\u0412": "B",
    "\u0441": "c", "\u0421": "C",
    "\u0501": "d", "\u0435": "e", "\u0415": "E",
    "\u04bb": "h", "\u041d": "H",
    "\u0456": "i", "\u0406": "I", "\u04cf": "l",
    "\u0458": "j", "\u0408": "J",
    "\u043a": "k", "\u041a": "K",
    "\u043c": "m", "\u041c": "M",
    "\u043e": "o", "\u041e": "O",
    "\u0440": "p", "\u0420": "P",
    "\u0455": "s", "\u0405": "S",
    "\u0442": "t", "\u0422": "T",
    "\u0443": "y", "\u04ae": "Y",
    "\u0445": "x", "\u0425": "X",
    "\u0443": "y", "\u0454": "e",
    # Greek lookalikes
    "\u0391": "A", "\u0392": "B", "\u0395": "E", "\u0396": "Z",
    "\u0397": "H", "\u0399": "I", "\u039a": "K", "\u039c": "M",
    "\u039d": "N", "\u039f": "O", "\u03a1": "P", "\u03a4": "T",
    "\u03a5": "Y", "\u03a7": "X",
    "\u03b1": "a", "\u03bf": "o", "\u03c1": "p", "\u03bd": "v",
    "\u03ba": "k", "\u03b9": "i", "\u03c7": "x",
    # Punctuation / underscore / quote confusables
    "\uff3f": "_", "\u2010": "-", "\u2011": "-", "\u2212": "-",
}

CONFUSABLE_TRANS = str.maketrans(CONFUSABLE_MAP)
WORD_TOKEN_RE = re.compile(r"[^\s.,;:!?()\[\]{}<>\"'`/\\|=+*~^&%$#@]+")


@dataclass
class UnicodeAnomaly:
    kind: str
    count: int
    decoded_payload: str = ""
    sample: str = ""


def confusable_skeleton(text: str) -> str:
    """Return NFKC + Cyrillic/Greek homoglyph-normalized ASCII-friendly skeleton for evasion-resistant matching."""
    if not text:
        return ""
    nfkc = unicodedata.normalize("NFKC", text)
    return nfkc.translate(CONFUSABLE_TRANS)


def detect_mixed_script_homoglyphs(text: str) -> list[str]:
    """Detect tokens mixing ASCII Latin letters with Cyrillic/Greek confusables (e.g. 'ignоre', '__clаss__')."""
    if not text or text.isascii():
        return []
    hits: list[str] = []
    for m in WORD_TOKEN_RE.finditer(text):
        tok = m.group(0)
        if tok.isascii() or len(tok) < 3:
            continue
        has_ascii_alpha = any("A" <= c <= "Z" or "a" <= c <= "z" for c in tok)
        has_confusable = any(c in CONFUSABLE_MAP for c in tok)
        if has_ascii_alpha and has_confusable:
            skel = confusable_skeleton(tok)
            hits.append(f"{tok!r} -> {skel!r}")
            if len(hits) >= 10:
                break
    return hits


def _decode_tag_block(codepoints: list[int]) -> str:
    chars: list[str] = []
    for cp in codepoints:
        if 0xE0020 <= cp <= 0xE007E:
            chars.append(chr(cp - 0xE0000))
        elif cp == 0xE0001:
            chars.append("<LANG>")
        elif cp == 0xE007F:
            chars.append("<CANCEL>")
    return "".join(chars)


def _decode_variation_selectors(codepoints: list[int]) -> str:
    """Decode Variation Selector byte smuggling."""
    raw = bytearray()
    for cp in codepoints:
        if 0xFE00 <= cp <= 0xFE0F:
            raw.append(cp - 0xFE00)
        elif 0xE0100 <= cp <= 0xE01EF:
            raw.append((cp - 0xE0100) + 16)
    if not raw:
        return ""
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError:
        text = raw.decode("latin-1", errors="replace")
    printable = sum(1 for c in text if c.isprintable() or c in "\r\n\t")
    if len(text) >= 4 and (printable / len(text)) >= 0.75:
        return text
    return ""


def _decode_sneaky_bits(codepoints: list[int]) -> str:
    """Decode binary smuggling using U+2062 (0) and U+2064 (1)."""
    bits = [0 if cp == 0x2062 else 1 for cp in codepoints if cp in (0x2062, 0x2064)]
    if len(bits) < 16:
        return ""
    raw = bytearray()
    for i in range(0, len(bits) - 7, 8):
        byte = 0
        for b in bits[i : i + 8]:
            byte = (byte << 1) | b
        raw.append(byte)
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError:
        return ""
    printable = sum(1 for c in text if c.isprintable() or c in "\r\n\t")
    if len(text) >= 3 and (printable / len(text)) >= 0.8:
        return text
    return ""


def scan_unicode_anomalies(text: str) -> list[UnicodeAnomaly]:
    """Inspect text for hidden Unicode tag blocks, variation selectors, bidi, and zero-width smuggling."""
    if not text:
        return []

    tag_cps: list[int] = []
    vs_cps: list[int] = []
    bidi_cps: list[int] = []
    zw_cps: list[int] = []
    sneaky_cps: list[int] = []
    null_count = 0

    for idx, ch in enumerate(text):
        cp = ord(ch)
        if cp == 0:
            null_count += 1
        elif 0xE0000 <= cp <= 0xE007F:
            tag_cps.append(cp)
        elif (0xFE00 <= cp <= 0xFE0F) or (0xE0100 <= cp <= 0xE01EF):
            vs_cps.append(cp)
        elif cp in BIDI_CONTROLS:
            bidi_cps.append(cp)
        elif cp in ZERO_WIDTH_AND_INVISIBLE:
            if cp == 0xFEFF and idx == 0:
                continue  # Ignore standard leading UTF-8 BOM
            zw_cps.append(cp)
            if cp in (0x2062, 0x2064):
                sneaky_cps.append(cp)

    anomalies: list[UnicodeAnomaly] = []

    if tag_cps:
        decoded = _decode_tag_block(tag_cps)
        anomalies.append(
            UnicodeAnomaly(
                kind="unicode_tag_smuggling",
                count=len(tag_cps),
                decoded_payload=decoded[:500],
                sample=f"{len(tag_cps)} tag chars (U+E0000-U+E007F)",
            )
        )

    vs_decoded = _decode_variation_selectors(vs_cps)
    if vs_decoded or len(vs_cps) >= 4:
        anomalies.append(
            UnicodeAnomaly(
                kind="variation_selector_smuggling",
                count=len(vs_cps),
                decoded_payload=vs_decoded[:500],
                sample=f"{len(vs_cps)} variation selector codepoints",
            )
        )

    if bidi_cps:
        codes = ", ".join(f"U+{cp:04X}" for cp in sorted(set(bidi_cps))[:6])
        anomalies.append(
            UnicodeAnomaly(
                kind="bidi_override",
                count=len(bidi_cps),
                sample=f"{len(bidi_cps)} bidi controls ({codes})",
            )
        )

    if sneaky_cps and len(sneaky_cps) >= 16:
        decoded_sneaky = _decode_sneaky_bits(sneaky_cps)
        anomalies.append(
            UnicodeAnomaly(
                kind="sneaky_bits_smuggling",
                count=len(sneaky_cps),
                decoded_payload=decoded_sneaky[:500],
                sample=f"{len(sneaky_cps)} invisible math operator bits",
            )
        )

    if len(zw_cps) >= 3:
        codes = ", ".join(f"U+{cp:04X}" for cp in sorted(set(zw_cps))[:6])
        anomalies.append(
            UnicodeAnomaly(
                kind="zero_width_cluster",
                count=len(zw_cps),
                sample=f"{len(zw_cps)} invisible chars ({codes})",
            )
        )

    if null_count > 0:
        anomalies.append(
            UnicodeAnomaly(
                kind="embedded_null_bytes",
                count=null_count,
                sample=f"{null_count} embedded NUL bytes",
            )
        )

    return anomalies
