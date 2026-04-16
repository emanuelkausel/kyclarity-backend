"""Chart-aware page decomposition for hard visual ownership documents.

This module keeps organigram handling layout-first. We extract short-lived OCR
regions with approximate geometry, cluster them into local chart neighborhoods,
and only then hand them to graph reconstruction. The goal is to avoid turning a
poster-like chart into one flat OCR blob before we reason about structure.
"""

from __future__ import annotations

import base64
import io
import re
from dataclasses import dataclass, field

import pytesseract
from PIL import Image, ImageOps

from config.runtime import VisualDocumentPage
from domain.normalization import normalize_whitespace

LEGAL_FORM_PATTERN = re.compile(
    r"\b(?:gmbh(?:\s*&\s*co\s*kg)?|ag|kg|og|ohg|scsp|s\.?\s*a\.?\s*r\.?\s*l\.?|sarl|privatstiftung|stiftung)\b",
    re.I,
)
PERCENT_PATTERN = re.compile(r"\d{1,3}(?:[.,]\d+)?\s*%")
REGISTER_PATTERN = re.compile(r"\b(?:fn|hrb|hra|rcs)\s*[:.]?\s*[a-z0-9/-]+\b", re.I)
ROLE_PATTERN = re.compile(
    r"\b(?:gf|geschäftsführer|geschaeftsfuehrer|vorstand|komplement[äa]r|kommanditist|director|g[eé]rant)\b",
    re.I,
)
FORMER_NAME_PATTERN = re.compile(r"^\((?:vormals|ehemals)\b.+\)$", re.I)
HEADING_PATTERN = re.compile(
    r"\b(?:projekte?\s+in|weitere\s+(?:deu|lux)|aut\s+spvs|lux\s+spvs|gruppe|target|owners?)\b",
    re.I,
)


@dataclass(frozen=True)
class ChartBBox:
    left: float
    top: float
    right: float
    bottom: float

    @property
    def width(self) -> float:
        return max(0.0, self.right - self.left)

    @property
    def height(self) -> float:
        return max(0.0, self.bottom - self.top)

    @property
    def center_x(self) -> float:
        return self.left + (self.width / 2.0)

    @property
    def center_y(self) -> float:
        return self.top + (self.height / 2.0)


@dataclass(frozen=True)
class ChartTextRegion:
    page: int | None
    text: str
    bbox: ChartBBox
    region_type: str
    block_id: str


@dataclass(frozen=True)
class ChartConnectorCandidate:
    page: int | None
    source_cluster_id: str
    target_cluster_id: str
    orientation: str
    strength: float


@dataclass
class ChartCluster:
    page: int | None
    cluster_id: str
    bbox: ChartBBox
    regions: list[ChartTextRegion] = field(default_factory=list)
    cluster_type: str = "mixed"

    @property
    def text(self) -> str:
        return normalize_whitespace(" | ".join(region.text for region in self.regions if region.text))


@dataclass
class ChartPageLayout:
    page: int | None
    regions: list[ChartTextRegion] = field(default_factory=list)
    clusters: list[ChartCluster] = field(default_factory=list)
    connectors: list[ChartConnectorCandidate] = field(default_factory=list)
    chart_signal_count: int = 0
    text_signal_count: int = 0
    quadrants_used: int = 0


def _decode_visual_page_image(visual_page: VisualDocumentPage) -> Image.Image | None:
    try:
        _header, encoded = visual_page.data_url.split(",", 1)
        with Image.open(io.BytesIO(base64.b64decode(encoded))) as image:
            return ImageOps.exif_transpose(image).convert("RGB")
    except Exception:
        return None


def _classify_region_text(text: str) -> str:
    normalized = normalize_whitespace(text)
    if not normalized:
        return "meta"
    if FORMER_NAME_PATTERN.fullmatch(normalized):
        return "alias_history"
    if ROLE_PATTERN.search(normalized):
        return "role"
    if PERCENT_PATTERN.search(normalized) and not LEGAL_FORM_PATTERN.search(normalized):
        return "percentage"
    if REGISTER_PATTERN.search(normalized) or LEGAL_FORM_PATTERN.search(normalized):
        return "entity"
    if HEADING_PATTERN.search(normalized):
        return "heading"
    return "meta"


def _union_bbox(regions: list[ChartTextRegion]) -> ChartBBox:
    return ChartBBox(
        left=min(region.bbox.left for region in regions),
        top=min(region.bbox.top for region in regions),
        right=max(region.bbox.right for region in regions),
        bottom=max(region.bbox.bottom for region in regions),
    )


def _cluster_regions(page: int | None, regions: list[ChartTextRegion]) -> list[ChartCluster]:
    if not regions:
        return []
    ordered = sorted(regions, key=lambda region: (region.bbox.top, region.bbox.left))
    clusters: list[list[ChartTextRegion]] = []
    for region in ordered:
        matched_cluster: list[ChartTextRegion] | None = None
        for candidate in clusters:
            bbox = _union_bbox(candidate)
            vertical_gap = region.bbox.top - bbox.bottom
            horizontal_overlap = min(region.bbox.right, bbox.right) - max(region.bbox.left, bbox.left)
            center_distance = abs(region.bbox.center_x - bbox.center_x)
            if vertical_gap <= 0.06 and (horizontal_overlap >= -0.03 or center_distance <= 0.12):
                matched_cluster = candidate
                break
        if matched_cluster is None:
            clusters.append([region])
        else:
            matched_cluster.append(region)

    built: list[ChartCluster] = []
    for index, cluster_regions in enumerate(clusters, start=1):
        counts: dict[str, int] = {}
        for region in cluster_regions:
            counts[region.region_type] = counts.get(region.region_type, 0) + 1
        dominant_type = sorted(counts.items(), key=lambda item: (item[1], item[0]), reverse=True)[0][0]
        built.append(
            ChartCluster(
                page=page,
                cluster_id=f"page-{page or 0}-cluster-{index}",
                bbox=_union_bbox(cluster_regions),
                regions=cluster_regions,
                cluster_type=dominant_type,
            )
        )
    return built


def _build_connector_candidates(page: int | None, clusters: list[ChartCluster]) -> list[ChartConnectorCandidate]:
    connectors: list[ChartConnectorCandidate] = []
    for index, left_cluster in enumerate(clusters):
        for right_cluster in clusters[index + 1 :]:
            same_column = abs(left_cluster.bbox.center_x - right_cluster.bbox.center_x) <= 0.08
            same_row = abs(left_cluster.bbox.center_y - right_cluster.bbox.center_y) <= 0.05
            vertical_gap = abs(right_cluster.bbox.center_y - left_cluster.bbox.center_y)
            horizontal_gap = abs(right_cluster.bbox.center_x - left_cluster.bbox.center_x)
            if same_column and 0.03 <= vertical_gap <= 0.35:
                connectors.append(
                    ChartConnectorCandidate(
                        page=page,
                        source_cluster_id=left_cluster.cluster_id,
                        target_cluster_id=right_cluster.cluster_id,
                        orientation="vertical",
                        strength=max(0.1, 1.0 - vertical_gap),
                    )
                )
            elif same_row and 0.03 <= horizontal_gap <= 0.35:
                connectors.append(
                    ChartConnectorCandidate(
                        page=page,
                        source_cluster_id=left_cluster.cluster_id,
                        target_cluster_id=right_cluster.cluster_id,
                        orientation="horizontal",
                        strength=max(0.1, 1.0 - horizontal_gap),
                    )
                )
    return connectors


def _page_quadrants_used(regions: list[ChartTextRegion]) -> int:
    quadrants: set[tuple[int, int]] = set()
    for region in regions:
        quadrants.add((0 if region.bbox.center_x < 0.5 else 1, 0 if region.bbox.center_y < 0.5 else 1))
    return len(quadrants)


def decompose_chart_visual_pages(visual_pages: list[VisualDocumentPage]) -> list[ChartPageLayout]:
    """Extract chart-aware OCR regions with approximate geometry per page."""

    layouts: list[ChartPageLayout] = []
    for visual_page in visual_pages:
        image = _decode_visual_page_image(visual_page)
        if image is None:
            continue
        width, height = image.size
        if width < 16 or height < 16:
            continue
        try:
            data = pytesseract.image_to_data(
                image,
                lang="deu+eng",
                config="--psm 11",
                output_type=pytesseract.Output.DICT,
            )
        except Exception:
            continue

        grouped_lines: dict[tuple[int, int, int], list[tuple[str, int, int, int, int]]] = {}
        item_count = len(data.get("text", []))
        for index in range(item_count):
            raw_text = normalize_whitespace(data["text"][index])
            if len(raw_text) < 2:
                continue
            conf = str(data.get("conf", [""] * item_count)[index]).strip()
            if conf and conf not in {"-1", ""}:
                try:
                    if float(conf) < 25.0:
                        continue
                except ValueError:
                    pass
            key = (
                int(data.get("block_num", [0] * item_count)[index] or 0),
                int(data.get("par_num", [0] * item_count)[index] or 0),
                int(data.get("line_num", [0] * item_count)[index] or 0),
            )
            grouped_lines.setdefault(key, []).append(
                (
                    raw_text,
                    int(data["left"][index]),
                    int(data["top"][index]),
                    int(data["width"][index]),
                    int(data["height"][index]),
                )
            )

        regions: list[ChartTextRegion] = []
        for block_index, (key, parts) in enumerate(sorted(grouped_lines.items()), start=1):
            text = normalize_whitespace(" ".join(part[0] for part in parts))
            if len(text) < 3:
                continue
            left = min(part[1] for part in parts) / width
            top = min(part[2] for part in parts) / height
            right = max(part[1] + part[3] for part in parts) / width
            bottom = max(part[2] + part[4] for part in parts) / height
            region_type = _classify_region_text(text)
            regions.append(
                ChartTextRegion(
                    page=visual_page.page,
                    text=text,
                    bbox=ChartBBox(left=left, top=top, right=right, bottom=bottom),
                    region_type=region_type,
                    block_id=f"page-{visual_page.page or 0}-block-{block_index}",
                )
            )

        clusters = _cluster_regions(visual_page.page, regions)
        connectors = _build_connector_candidates(visual_page.page, clusters)
        chart_signal_count = sum(
            1
            for region in regions
            if region.region_type in {"entity", "percentage", "role", "alias_history"}
        ) + len(connectors)
        text_signal_count = sum(1 for region in regions if region.region_type in {"meta", "heading"})
        layouts.append(
            ChartPageLayout(
                page=visual_page.page,
                regions=regions,
                clusters=clusters,
                connectors=connectors,
                chart_signal_count=chart_signal_count,
                text_signal_count=text_signal_count,
                quadrants_used=_page_quadrants_used(regions),
            )
        )
    return layouts

