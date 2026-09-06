"""Privacy boundaries and redaction helpers.

These helpers sit on every boundary where sensitive KYC payloads could escape
their intended scope: logs, upstream prompts, and request-local buffers.
"""

from __future__ import annotations

import base64
import binascii
import io
import math
import re
import unicodedata
from typing import Any

import pytesseract
from PIL import Image, ImageDraw, ImageOps, ImageStat

from config.runtime import (
    PRIVACY_ENABLE_PSEUDONYMIZATION,
    SENSITIVE_LOG_FIELD_NAMES,
    DocumentSegment,
    UploadedFilePayload,
    VisualDocumentPage,
)


class OutboundPrivacyError(ValueError):
    """Raised when an outbound model payload cannot be proven identity-safe."""


_IDENTITY_NUMBER_LABEL = re.compile(
    r"(?ix)\b(?:"
    r"(?:doc|d[0o]c)(?:ument|urnent)?\s*(?:num[b8]er|nurn[b8]er|n[0o]\.?|nr\.?)|"
    r"dokument[\s/\-]*(?:nummer|nr\.?)|"
    r"personalausweis[\s/\-]*(?:nummer|nr\.?)|"
    r"pass(?:port|p[0o]rt)?[\s/\-]*(?:num[b8]er|nurn[b8]er|n[0o]\.?|nr\.?|nummer)|"
    r"reisepass[\s/\-]*(?:nummer|nr\.?)|"
    r"ausweis[\s/\-]*(?:nummer|nr\.?)|"
    r"identity\s*(?:card\s*)?(?:number|no\.?|nr\.?)|"
    r"id[\s/\-]*(?:number|no\.?|nr\.?)|"
    r"n[uú]m[eé]ro\s+(?:du\s+document|de\s+passeport|del?\s+documento|"
    r"de\s+pasaporte|do\s+documento|do\s+passaporte)|"
    r"(?:documento|passaporto)[\s/\-]*(?:numero|n[uú]mero|n[º°])|"
    r"(?:document|paspoort)[\s/\-]*nummer"
    r")\s*[:#;,.\-–—|]*\s*"
    r"(?P<value>[A-Z0-9][A-Z0-9<\- ./]{3,30})"
)
_BIRTH_DATE_LABEL = re.compile(
    r"(?ix)\b(?:"
    r"date\s+[0o]f\s+[b8][i1l]rth|[b8][i1l]rth\s*date|"
    r"d[\s._/|\-]*[0o][\s._/|\-]*[b8]|"
    r"born(?:\s+on)?|"
    r"geburts\s*(?:datum|tag)|geb\.?[\s/\-]*(?:datum|tag)|geboren(?:\s+am)?|geb\.?|"
    r"date\s+de\s+naissance|fecha\s+de\s+nacimiento|data\s+de\s+nascimento|"
    r"data\s+di\s+nascita|geboorte\s*datum"
    r")\s*[:;,.\-–—|]*\s*"
    r"(?P<value>"
    r"[0-9OILB]{1,2}\s*[./\-]\s*[0-9OILB]{1,2}\s*[./\-]\s*[0-9OILB]{2,4}|"
    r"[0-9OILB]{4}\s*[./\-]\s*[0-9OILB]{1,2}\s*[./\-]\s*[0-9OILB]{1,2}|"
    r"[0-9OILB]{1,2}\s+(?:JAN|FEB|MAR|APR|MAY|JUN|JUL|AUG|SEP|OCT|NOV|DEC)[A-Z]*\s+[0-9OILB]{2,4}"
    r")"
)
_IDENTITY_LABEL_WITHOUT_VALUE = re.compile(
    r"(?ix)\b(?:"
    r"(?:doc|d[0o]c)(?:ument|urnent)?\s*(?:num[b8]er|nurn[b8]er|n[0o]\.?|nr\.?)|"
    r"dokument[\s/\-]*(?:nummer|nr\.?)|"
    r"personalausweis[\s/\-]*(?:nummer|nr\.?)|"
    r"pass(?:port|p[0o]rt)?[\s/\-]*(?:num[b8]er|nurn[b8]er|n[0o]\.?|nr\.?|nummer)|"
    r"reisepass[\s/\-]*(?:nummer|nr\.?)|ausweis[\s/\-]*(?:nummer|nr\.?)|"
    r"identity\s*(?:card\s*)?(?:number|no\.?|nr\.?)|id[\s/\-]*(?:number|no\.?|nr\.?)|"
    r"n[uú]m[eé]ro\s+(?:du\s+document|de\s+passeport|del?\s+documento|"
    r"de\s+pasaporte|do\s+documento|do\s+passaporte)|"
    r"(?:documento|passaporto)[\s/\-]*(?:numero|n[uú]mero|n[º°])|"
    r"(?:document|paspoort)[\s/\-]*nummer|"
    r"date\s+[0o]f\s+[b8][i1l]rth|[b8][i1l]rth\s*date|"
    r"d[\s._/|\-]*[0o][\s._/|\-]*[b8]|geburts\s*(?:datum|tag)|"
    r"born(?:\s+on)?|geb\.?[\s/\-]*(?:datum|tag)|geboren(?:\s+am)?|geb\.?|"
    r"date\s+de\s+naissance|fecha\s+de\s+nacimiento|data\s+de\s+nascimento|"
    r"data\s+di\s+nascita|geboorte\s*datum)\b"
)
_MRZ_PREFIX = re.compile(r"(?i)\b[PIVAC]\s*<\s*[A-Z0-9]{3}[A-Z0-9<\s]{8,}")
_MRZ_DENSE_LINE = re.compile(r"(?i)^[A-Z0-9<\s]{25,}$")
_MRZ_SECOND_ROW = re.compile(
    r"(?i)^[A-Z0-9<]{9}[0-9OIL<][A-Z<]{3}[0-9OIL<]{6}[0-9OIL<]"
    r"[MFX<][0-9OIL<]{6}[0-9OIL<][A-Z0-9<]{4,}$"
)
_OCR_IDENTITY_LABEL_MARKERS = (
    "documentnumber",
    "documentno",
    "documentnr",
    "documentnurnber",
    "docurnentnumber",
    "docurnentnurnber",
    "dokumentnummer",
    "dokumentnr",
    "passportnumber",
    "passportno",
    "passportnr",
    "passportnurnber",
    "passnummer",
    "passnr",
    "reisepassnummer",
    "reisepassnr",
    "ausweisnummer",
    "ausweisnr",
    "personalausweisnummer",
    "personalausweisnr",
    "identitycardnumber",
    "identitynumber",
    "idnumber",
    "idno",
    "idnr",
    "numerodudocument",
    "numerodepasseport",
    "numerodeldocumento",
    "numerodedocumento",
    "numerodepasaporte",
    "numerododocumento",
    "numerodopassaporte",
    "documentonumero",
    "passaportonumero",
    "documentnummer",
    "paspoortnummer",
    "dateofbirth",
    "date0fbirth",
    "birthdate",
    "dob",
    "born",
    "bornon",
    "geb",
    "gebdatum",
    "geburtsdatum",
    "geburtsdaturn",
    "datedenaissance",
    "fechadenacimiento",
    "datadenascimento",
    "datadinascita",
    "geboortedatum",
)
_SHORT_OCR_IDENTITY_LABEL_MARKERS = {"born", "dob", "geb"}
_MIN_OCR_TOKEN_CONFIDENCE = 40.0
_IMAGE_WITHHELD_PRIVACY_TEXT = "[IMAGE_WITHHELD_BY_PRIVACY_GUARD]"
VISION_INPUT_WITHHELD_AMBIGUITY = "privacy:vision_input_withheld"
_UUID_TEXT = re.compile(
    r"(?i)\b[0-9a-f]{8}-[0-9a-f]{4}-[1-5][0-9a-f]{3}-[89ab][0-9a-f]{3}-[0-9a-f]{12}\b"
)


def _fold_ocr_label_candidates(text: str) -> tuple[str, ...]:
    """Return compact label spellings with only common OCR confusions normalized."""

    folded = re.sub(
        r"[^a-z0-9]",
        "",
        unicodedata.normalize("NFKD", text or "").encode("ascii", "ignore").decode().lower(),
    )
    # These substitutions are used only for matching known identity labels;
    # the source text itself is never globally rewritten or reinterpreted.
    canonical_i = folded.translate(str.maketrans({"0": "o", "1": "i", "8": "b"}))
    canonical_l = folded.translate(str.maketrans({"0": "o", "1": "l", "8": "b"}))
    candidates = {
        folded,
        canonical_i,
        canonical_l,
        canonical_i.replace("rn", "m"),
        canonical_l.replace("rn", "m"),
    }
    return tuple(candidate for candidate in candidates if candidate)


def _looks_like_mrz_line(text: str) -> bool:
    """Recognize both canonical MRZ rows and common whitespace-heavy OCR variants."""

    normalized = unicodedata.normalize("NFKC", text or "").translate(
        str.maketrans(
            {
                "«": "<",
                "‹": "<",
                "〈": "<",
                "《": "<",
                "≤": "<",
                "»": "<",
                "›": "<",
                ">": "<",
                "|": "<",
            }
        )
    )
    compact = re.sub(r"\s+", "", normalized).upper()
    if _MRZ_PREFIX.search(normalized):
        return True
    if _MRZ_SECOND_ROW.fullmatch(compact):
        return True
    return bool(
        len(compact) >= 25
        and _MRZ_DENSE_LINE.fullmatch(normalized.strip())
        and (compact.count("<") >= 2 or (sum(char.isdigit() for char in compact) >= 8 and "<" in compact))
    )


def _contains_ocr_identity_label(text: str) -> bool:
    """Catch spacing and character-confusion variants missed by readable regexes."""

    for candidate in _fold_ocr_label_candidates(text):
        for marker in _OCR_IDENTITY_LABEL_MARKERS:
            if marker in _SHORT_OCR_IDENTITY_LABEL_MARKERS:
                # Short abbreviations must start the compact line. Substring
                # matching would otherwise erase ordinary words such as
                # ``Ergebnis`` or product names containing ``dob``.
                if candidate.startswith(marker):
                    return True
            elif marker in candidate:
                return True
    return False


def _identity_label_occupies_complete_line(text: str) -> bool:
    """Return whether an OCR label expects its value on a following line."""

    return any(
        candidate in _OCR_IDENTITY_LABEL_MARKERS
        for candidate in _fold_ocr_label_candidates(text)
    )


def _is_identity_label_fragment(text: str) -> bool:
    """Recognize only prefixes of known labels for bounded cross-line binding."""

    return any(
        len(candidate) >= 3
        and any(marker.startswith(candidate) for marker in _OCR_IDENTITY_LABEL_MARKERS)
        for candidate in _fold_ocr_label_candidates(text)
    )


def redact_identity_text_for_upstream(text: Any) -> str:
    """Remove direct identity identifiers from model-bound text unconditionally.

    This is intentionally narrower than log sanitization: company register
    numbers, ownership values, and ordinary corporate dates remain available
    to extraction, while passport/document identifiers, birth dates, and MRZ
    rows are removed immediately before an external call.
    """

    normalized = unicodedata.normalize("NFKC", "" if text is None else str(text))
    redacted_lines: list[str] = []
    redact_next_identity_value = False
    pending_identity_label = ""
    for line in normalized.splitlines(keepends=True):
        content = line.rstrip("\r\n")
        ending = line[len(content) :]
        if _looks_like_mrz_line(content):
            redacted_lines.append("[REDACTED_MRZ]" + ending)
            redact_next_identity_value = False
            continue
        if redact_next_identity_value and not content.strip():
            # OCR frequently separates a label and value with an empty row.
            redacted_lines.append(content + ending)
            continue
        if redact_next_identity_value:
            redacted_lines.append("[REDACTED_IDENTITY_VALUE]" + ending)
            redact_next_identity_value = False
            pending_identity_label = ""
            continue
        if pending_identity_label and not content.strip():
            # OCR can insert blank rows in the middle of a damaged label.
            redacted_lines.append(content + ending)
            continue
        if pending_identity_label:
            combined_label = f"{pending_identity_label} {content}"
            if _contains_ocr_identity_label(combined_label):
                # The current physical row contains either the remaining label
                # fragment or its value. Removing that whole row avoids trying
                # to splice a value out of damaged multi-line OCR.
                redacted_lines.append("[REDACTED_IDENTITY_LINE]" + ending)
                redact_next_identity_value = _identity_label_occupies_complete_line(
                    combined_label
                )
                pending_identity_label = ""
                continue
            pending_identity_label = (
                combined_label if _is_identity_label_fragment(combined_label) else ""
            )
        redacted = _IDENTITY_NUMBER_LABEL.sub(
            lambda match: match.group(0)[: match.start("value") - match.start()] + "[REDACTED_DOCUMENT_NUMBER]",
            content,
        )
        redacted = _BIRTH_DATE_LABEL.sub(
            lambda match: match.group(0)[: match.start("value") - match.start()] + "[REDACTED_BIRTH_DATE]",
            redacted,
        )
        ambiguous_identity_line = (
            _contains_ocr_identity_label(content)
            and "[REDACTED_DOCUMENT_NUMBER]" not in redacted
            and "[REDACTED_BIRTH_DATE]" not in redacted
        )
        if ambiguous_identity_line:
            # Heavily spaced OCR is not safe to edit token-by-token. Removing
            # the complete local line avoids leaving a partially recognized ID.
            redacted = "[REDACTED_IDENTITY_LINE]"
        # Only a label that occupies the complete physical line can bind the
        # following row. An already removed label/value row must not erase an
        # unrelated corporate fact on the next line.
        redact_next_identity_value = _identity_label_occupies_complete_line(content)
        if not redact_next_identity_value and _is_identity_label_fragment(content):
            pending_identity_label = content
        elif not pending_identity_label:
            pending_identity_label = ""
        redacted_lines.append(redacted + ending)
    # ``splitlines`` returns an empty list for the empty string and does not
    # preserve a final empty line. Both cases are safe and semantically inert.
    return "".join(redacted_lines) if redacted_lines else normalized


def _decode_local_image(data_url: str) -> Image.Image:
    """Decode only inline raster data that can be inspected before egress."""

    if (
        not isinstance(data_url, str)
        or not data_url.startswith("data:image/")
        or ";base64," not in data_url
    ):
        raise OutboundPrivacyError("Image input is not locally inspectable.")
    try:
        _header, encoded = data_url.split(",", 1)
        raw = base64.b64decode(encoded, validate=True)
        with Image.open(io.BytesIO(raw)) as image:
            return ImageOps.exif_transpose(image).convert("RGB")
    except (ValueError, binascii.Error, OSError) as exc:
        raise OutboundPrivacyError("Image input could not be inspected safely.") from exc


def _ocr_line_records(image: Image.Image) -> list[dict[str, Any]]:
    """Return OCR text and aggregate bounds for each physical image line."""

    try:
        data = pytesseract.image_to_data(
            image,
            output_type=pytesseract.Output.DICT,
            config="--psm 11",
            timeout=15,
        )
    except Exception as exc:
        raise OutboundPrivacyError("Local image identity screening was unavailable.") from exc
    required = {
        "text",
        "conf",
        "left",
        "top",
        "width",
        "height",
        "block_num",
        "par_num",
        "line_num",
    }
    if not isinstance(data, dict) or not required.issubset(data):
        raise OutboundPrivacyError("Local image identity screening was incomplete.")

    grouped: dict[tuple[int, int, int], list[tuple[str, int, int, int, int, float]]] = {}
    token_count = len(data.get("text") or [])
    try:
        for index in range(token_count):
            token = str(data["text"][index] or "").strip()
            if not token:
                continue
            confidence = float(data["conf"][index])
            if not math.isfinite(confidence):
                raise ValueError("non-finite OCR confidence")
            key = (
                int(data["block_num"][index]),
                int(data["par_num"][index]),
                int(data["line_num"][index]),
            )
            grouped.setdefault(key, []).append(
                (
                    token,
                    int(data["left"][index]),
                    int(data["top"][index]),
                    int(data["width"][index]),
                    int(data["height"][index]),
                    confidence,
                )
            )
    except (IndexError, KeyError, TypeError, ValueError) as exc:
        raise OutboundPrivacyError("Local image identity screening was incomplete.") from exc

    records: list[dict[str, Any]] = []
    for tokens in grouped.values():
        left = min(token[1] for token in tokens)
        top = min(token[2] for token in tokens)
        right = max(token[1] + token[3] for token in tokens)
        bottom = max(token[2] + token[4] for token in tokens)
        records.append(
            {
                "text": " ".join(token[0] for token in sorted(tokens, key=lambda item: item[1])),
                "box": (left, top, right, bottom),
                # Coverage is checked per OCR token. A single aggregate line
                # rectangle could otherwise conceal an unrecognized identity
                # value positioned between two harmless recognized tokens.
                "boxes": [
                    (token[1], token[2], token[1] + token[3], token[2] + token[4])
                    for token in tokens
                ],
                "top": top,
                "confidence": min(token[5] for token in tokens),
            }
        )
    return sorted(records, key=lambda record: (record["top"], record["box"][0]))


def _visible_foreground_mask(image: Image.Image) -> Image.Image:
    """Build a conservative mask for visible non-background pixels."""

    grayscale = ImageOps.grayscale(image)
    # Corporate document renders use a light page background. Treating every
    # materially darker pixel as unexplained ink intentionally rejects photos,
    # dark canvases, and diagrams whose content OCR cannot account for.
    return grayscale.point(lambda pixel: 255 if pixel < 245 else 0)


def _assert_complete_ocr_coverage(
    image: Image.Image,
    records: list[dict[str, Any]],
) -> None:
    """Fail closed unless confident OCR bounds account for all visible ink."""

    foreground = _visible_foreground_mask(image)
    total_foreground = foreground.histogram()[255]
    if total_foreground == 0:
        return
    if not records:
        raise OutboundPrivacyError("Image text could not be screened reliably.")

    uncovered = foreground.copy()
    coverage_draw = ImageDraw.Draw(uncovered)
    margin = max(3, round(min(image.size) * 0.005))
    try:
        for record in records:
            confidence = float(record["confidence"])
            token_boxes = record.get("boxes")
            if (
                not math.isfinite(confidence)
                or confidence < _MIN_OCR_TOKEN_CONFIDENCE
                or not isinstance(token_boxes, list)
                or not token_boxes
            ):
                raise ValueError("unreliable OCR record")
            for token_box in token_boxes:
                left, top, right, bottom = (int(value) for value in token_box)
                if (
                    right <= left
                    or bottom <= top
                    or right <= 0
                    or bottom <= 0
                    or left >= image.width
                    or top >= image.height
                ):
                    raise ValueError("unreliable OCR record")
                coverage_draw.rectangle(
                    (
                        max(0, left - margin),
                        max(0, top - margin),
                        min(image.width, right + margin),
                        min(image.height, bottom + margin),
                    ),
                    fill=0,
                )
    except (KeyError, TypeError, ValueError) as exc:
        raise OutboundPrivacyError("Local image identity screening was incomplete.") from exc

    unexplained_foreground = uncovered.histogram()[255]
    # Bounding-box margins already absorb glyph antialiasing. Any remaining
    # visible pixel is content the OCR pass did not account for, so the image
    # cannot be proven safe and must remain local.
    if unexplained_foreground:
        raise OutboundPrivacyError("Image contained visible regions outside reliable OCR coverage.")


def redact_identity_image_for_upstream(data_url: str) -> str:
    """Redact identity-bearing OCR lines, or fail closed when screening is unreliable."""

    image = _decode_local_image(data_url)
    records = _ocr_line_records(image)
    if not records:
        # A truly blank raster cannot carry a visible identifier. A non-blank
        # raster with no OCR result is not reliably redactable and must stay
        # local rather than being treated as evidence of absence.
        grayscale = image.convert("L")
        if ImageStat.Stat(grayscale).var[0] > 1.0 or _visible_foreground_mask(image).getbbox():
            raise OutboundPrivacyError("Image text could not be screened reliably.")
        # Emit a fresh blank canvas rather than copying uniform source pixels;
        # this also removes any low-bit payload not visible to the OCR pass.
        image = Image.new("RGB", image.size, "white")
        buffer = io.BytesIO()
        image.save(buffer, format="PNG", optimize=True)
        return "data:image/png;base64," + base64.b64encode(buffer.getvalue()).decode("ascii")

    _assert_complete_ocr_coverage(image, records)

    sensitive_indices: set[int] = set()
    for index, record in enumerate(records):
        text = record["text"]
        has_complete_identity_value = bool(
            _IDENTITY_NUMBER_LABEL.search(text) or _BIRTH_DATE_LABEL.search(text)
        )
        has_identity_label = bool(
            _IDENTITY_LABEL_WITHOUT_VALUE.search(text) or _contains_ocr_identity_label(text)
        )
        if has_identity_label and not has_complete_identity_value:
            # OCR did not bind the label to a value on this line. Guessing at
            # another row/column would not be a reliable pixel redaction.
            raise OutboundPrivacyError("Image identity fields could not be localized safely.")
        sensitive = bool(
            _looks_like_mrz_line(text)
            or has_complete_identity_value
        )
        if sensitive:
            sensitive_indices.add(index)

    if not sensitive_indices:
        # Re-encoding strips EXIF and ancillary metadata even when no visible
        # identity field was detected.
        buffer = io.BytesIO()
        image.save(buffer, format="PNG", optimize=True)
        return "data:image/png;base64," + base64.b64encode(buffer.getvalue()).decode("ascii")

    redacted = image.copy()
    draw = ImageDraw.Draw(redacted)
    margin = max(3, round(min(image.size) * 0.005))
    for index in sensitive_indices:
        _left, top, _right, bottom = records[index]["box"]
        # Remove the complete physical row. OCR boxes can omit a low-confidence
        # trailing character, which is unacceptable for document identifiers.
        draw.rectangle(
            (
                0,
                max(0, top - margin),
                image.width,
                min(image.height, bottom + margin),
            ),
            fill="white",
        )

    # Verify the result with a second local OCR pass. If the sensitive pattern
    # remains detectable, no image leaves this process.
    verification_records = _ocr_line_records(redacted)
    _assert_complete_ocr_coverage(redacted, verification_records)
    if any(
        _looks_like_mrz_line(record["text"])
        or _IDENTITY_NUMBER_LABEL.search(record["text"])
        or _BIRTH_DATE_LABEL.search(record["text"])
        or _contains_ocr_identity_label(record["text"])
        for record in verification_records
    ):
        raise OutboundPrivacyError("Image identity redaction could not be verified.")

    buffer = io.BytesIO()
    redacted.save(buffer, format="PNG", optimize=True)
    encoded = base64.b64encode(buffer.getvalue()).decode("ascii")
    return f"data:image/png;base64,{encoded}"


def prepare_external_model_payload(
    value: Any,
    *,
    ambiguity_flags: set[str] | None = None,
) -> Any:
    """Copy and sanitize every model-bound leaf and report safe degradation codes."""

    if isinstance(value, str):
        if value.lstrip().lower().startswith("data:"):
            raise OutboundPrivacyError("Unclassified inline binary input is not allowed.")
        return redact_identity_text_for_upstream(value)
    if isinstance(value, (bytes, bytearray, memoryview)):
        raise OutboundPrivacyError("Binary model input is not locally redactable.")
    if isinstance(value, list):
        return [
            prepare_external_model_payload(item, ambiguity_flags=ambiguity_flags)
            for item in value
        ]
    if isinstance(value, tuple):
        return [
            prepare_external_model_payload(item, ambiguity_flags=ambiguity_flags)
            for item in value
        ]
    if isinstance(value, dict):
        for key in value:
            if not isinstance(key, str) or redact_identity_text_for_upstream(key) != key:
                raise OutboundPrivacyError("Model input contains an unsafe field name.")
        if value.get("type") == "input_image":
            image_url = value.get("image_url")
            try:
                redacted_image_url = redact_identity_image_for_upstream(image_url)
            except OutboundPrivacyError:
                # Withhold only the untrusted raster so hybrid requests can
                # still use their independently sanitized text. Replacing the
                # complete image part guarantees that no original pixels or
                # base64 bytes cross the boundary and makes the degradation
                # explicit in the provider payload.
                if ambiguity_flags is not None:
                    ambiguity_flags.add(VISION_INPUT_WITHHELD_AMBIGUITY)
                return {
                    "type": "input_text",
                    "text": _IMAGE_WITHHELD_PRIVACY_TEXT,
                }
            return {
                key: (
                    redacted_image_url
                    if key == "image_url"
                    else prepare_external_model_payload(
                        nested,
                        ambiguity_flags=ambiguity_flags,
                    )
                )
                for key, nested in value.items()
            }
        if value.get("type") == "input_file" or "file_data" in value:
            raise OutboundPrivacyError("Raw file model input is not allowed.")
        sanitized: dict[str, Any] = {}
        for key, nested in value.items():
            sanitized[key] = prepare_external_model_payload(
                nested,
                ambiguity_flags=ambiguity_flags,
            )
        return sanitized
    if value is None or isinstance(value, (bool, int, float)):
        return value
    # SDK input shapes are composed only of the primitives handled above.
    # Refuse custom serializer objects because their hidden string/binary state
    # would otherwise bypass the last inspectable privacy boundary.
    raise OutboundPrivacyError("Model input contains an unsupported value type.")


def clear_uploaded_file_payloads(file_payloads: list[UploadedFilePayload]) -> None:
    """Drop raw document bytes as soon as processing no longer needs them."""

    for payload in file_payloads:
        payload.raw = b""


def clear_document_segments(segments: list[DocumentSegment]) -> None:
    """Wipe request-local extracted text once downstream processing is finished."""

    for segment in segments:
        segment.text = ""


def clear_visual_pages(visual_pages: list[VisualDocumentPage]) -> None:
    """Wipe in-memory image payloads after multimodal processing finishes."""

    for visual_page in visual_pages:
        visual_page.data_url = ""


def sanitize_text_for_logs(text: Any, *, max_length: int = 240) -> str:
    """Redact common personal and secret-bearing patterns from log strings."""

    if text is None:
        return ""
    sanitized = redact_identity_text_for_upstream(text)
    sanitized = _UUID_TEXT.sub("[redacted_uuid]", sanitized)
    sanitized = re.sub(r"data:[^,]+,[A-Za-z0-9+/=]+", "[redacted_data_url]", sanitized)
    sanitized = re.sub(r"(?i)(api[_-]?key|authorization)\s*[:=]\s*(?:bearer\s+)?[^,\s]+", r"\1=[redacted]", sanitized)
    sanitized = re.sub(r"(?i)\bbearer\s+[^,\s]+", "bearer [redacted]", sanitized)
    sanitized = re.sub(r"\b[\w.+-]+@[\w.-]+\.[A-Za-z]{2,}\b", "[redacted_email]", sanitized)
    sanitized = re.sub(r"\b\d{1,2}[./-]\d{1,2}[./-]\d{2,4}\b", "[redacted_date]", sanitized)
    sanitized = re.sub(r"\b(?:EUR|USD|CHF|GBP)\s*\d[\d\s.,']*\b|[€$£]\s*\d[\d\s.,']*", "[redacted_amount]", sanitized)
    sanitized = re.sub(r"\b\d{1,3}(?:[.,]\d+)?\s*%", "[redacted_percent]", sanitized)
    sanitized = re.sub(r"\bFN\s*\d+\s*[A-Za-z]?\b", "[redacted_registration]", sanitized, flags=re.I)
    sanitized = re.sub(
        r"\b[A-ZÄÖÜ][A-Za-zÄÖÜäöüß.-]+(?:straße|strasse|gasse|weg|platz|allee|asse|road|street|lane)\s+\d[\w/-]*",
        "[redacted_address]",
        sanitized,
        flags=re.I,
    )
    sanitized = re.sub(r"\b(?:[A-ZÄÖÜ][a-zäöüß]+(?:\s+[A-ZÄÖÜ][a-zäöüß]+){1,3})\b", "[redacted_name]", sanitized)
    sanitized = re.sub(r"\s+", " ", sanitized).strip()
    return sanitized[:max_length]


def sanitize_value_for_logging(value: Any) -> Any:
    """Recursively sanitize structured values before they reach JSON logs."""

    if value is None:
        return None
    if isinstance(value, dict):
        sanitized: dict[str, Any] = {}
        items = list(value.items())
        for key, nested in items[:20]:
            if str(key).lower() in SENSITIVE_LOG_FIELD_NAMES:
                sanitized[key] = "[redacted]"
            else:
                sanitized[key] = sanitize_value_for_logging(nested)
        if len(items) > 20:
            sanitized["_truncated_keys"] = len(items) - 20
        return sanitized
    if isinstance(value, list):
        return [sanitize_value_for_logging(item) for item in value[:20]]
    if isinstance(value, tuple):
        return [sanitize_value_for_logging(item) for item in value[:20]]
    if isinstance(value, (int, float, bool)):
        return value
    return sanitize_text_for_logs(value)


def privacy_transform_text_for_upstream(text: str) -> str:
    """Apply mandatory identity redaction plus optional broader pseudonymization."""

    # Identity identifiers are never controlled by the broad minimization or
    # pseudonymization feature flags. Those flags may reduce more data, but
    # disabling them must not reopen the final outbound privacy boundary.
    transformed = redact_identity_text_for_upstream(text)
    if PRIVACY_ENABLE_PSEUDONYMIZATION:
        transformed = re.sub(r"\b\d{1,2}[./-]\d{1,2}[./-]\d{2,4}\b", "[DATE]", transformed)
        transformed = re.sub(r"\b[\w.+-]+@[\w.-]+\.[A-Za-z]{2,}\b", "[EMAIL]", transformed)
        transformed = re.sub(r"\b(?:FN|HRB|HRA|RCS|CHE|UID|VAT)\s*[:.-]?\s*[\w./-]+\b", "[REGISTRATION]", transformed, flags=re.I)
    transformed = unicodedata.normalize("NFKC", transformed)
    return transformed
