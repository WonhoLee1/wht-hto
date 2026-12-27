"""Reusable offline HTML guide builder with linked PNG figures for WHT-HTO benchmarks."""
from __future__ import annotations

import html
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


@dataclass
class FigureCard:
    """Specification for a clickable PNG figure embedded in a benchmark HTML guide.

    Attributes:
        title: Heading displayed above the figure.
        rel_src: Relative POSIX path from the HTML file directory to the PNG asset.
        caption: Friendly Korean explanation telling readers what to look for in the figure.
    """

    title: str
    rel_src: str
    caption: str


@dataclass
class QaItem:
    """Frequently asked question and plain-language answer pair for a benchmark guide.

    Attributes:
        question: Reader question in Korean.
        answer: Plain-language technical answer grounded in solver code and outputs.
    """

    question: str
    answer: str


@dataclass
class BenchmarkReportSpec:
    """Structured content specification for a single benchmark explanation HTML page.

    Attributes:
        benchmark_id: Short identifier (e.g., ``"S01"``, ``"D03"``, ``"QS"``).
        stage_label: Stage badge text (e.g., ``"Stage 1 · 정적 표준"``).
        title: Main Korean heading of the guide.
        subtitle: Concise one-line summary beneath the title.
        script_rel_path: Repository-relative path to the executable Python example.
        run_command: Exact PowerShell command to reproduce outputs.
        purpose_paragraphs: Plain-language paragraphs explaining why this benchmark exists.
        key_concepts: List of ``(term, explanation)`` pairs clarifying technical vocabulary.
        kpi_cards: List of ``(label, value, note)`` cards shown at the top of the report.
        figures: List of ``FigureCard`` entries linked with relative paths.
        table_title: Heading for the quantitative comparison table.
        table_headers: Column header names.
        table_rows: Table rows matching ``len(table_headers)``.
        how_to_read: Bullet points explaining how to interpret figures and metrics.
        qa_items: Frequently asked questions addressing subtle concepts or caveats.
        caveats: Honest limitations or notes observed in actual verification runs.
        nav_links: Optional list of ``(label, rel_href)`` navigation buttons.
    """

    benchmark_id: str
    stage_label: str
    title: str
    subtitle: str
    script_rel_path: str
    run_command: str
    purpose_paragraphs: list[str]
    key_concepts: list[tuple[str, str]]
    kpi_cards: list[tuple[str, str, str]]
    figures: list[FigureCard]
    table_title: str
    table_headers: list[str]
    table_rows: list[list[str]]
    how_to_read: list[str]
    qa_items: list[QaItem]
    caveats: list[str] = field(default_factory=list)
    nav_links: list[tuple[str, str]] = field(default_factory=list)
    extra_tables: list[tuple[str, list[str], list[list[str]]]] = field(default_factory=list)


_BASE_CSS: str = """
:root {
  --bg: #f4f6fb;
  --card: #ffffff;
  --ink: #0f172a;
  --muted: #475569;
  --accent: #0f766e;
  --accent-soft: #ccfbf1;
  --blue: #1d4ed8;
  --blue-soft: #dbeafe;
  --warn-bg: #fffbeb;
  --warn-bd: #d97706;
  --border: #e2e8f0;
  --shadow: 0 4px 18px rgba(15, 23, 42, 0.06);
}
* { box-sizing: border-box; }
body {
  margin: 0;
  font-family: "Malgun Gothic", "NanumGothic", system-ui, -apple-system, sans-serif;
  background: var(--bg);
  color: var(--ink);
  line-height: 1.68;
  font-size: 14.5px;
}
.topbar {
  position: sticky;
  top: 0;
  z-index: 20;
  background: rgba(15, 23, 42, 0.96);
  color: #fff;
  border-bottom: 1px solid #334155;
  backdrop-filter: blur(6px);
}
.topbar-inner {
  max-width: 1240px;
  margin: 0 auto;
  padding: 10px 22px;
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 12px;
  flex-wrap: wrap;
}
.brand { font-weight: 700; font-size: 14px; letter-spacing: 0.2px; }
.brand span { color: #5eead4; }
.nav-links { display: flex; gap: 8px; flex-wrap: wrap; }
.nav-links a {
  color: #e2e8f0;
  text-decoration: none;
  font-size: 12.5px;
  padding: 5px 11px;
  border: 1px solid #475569;
  border-radius: 999px;
  transition: all 0.15s ease;
}
.nav-links a:hover { background: #0f766e; border-color: #0f766e; color: #fff; }
.container { max-width: 1240px; margin: 0 auto; padding: 26px 22px 54px; }
.hero {
  background: linear-gradient(135deg, #0f172a 0%, #134e4a 100%);
  color: #fff;
  border-radius: 16px;
  padding: 28px 30px;
  box-shadow: var(--shadow);
  margin-bottom: 22px;
}
.badge {
  display: inline-block;
  padding: 3px 10px;
  border-radius: 999px;
  font-size: 12px;
  font-weight: 700;
  background: rgba(94, 234, 212, 0.2);
  color: #99f6e4;
  border: 1px solid rgba(94, 234, 212, 0.45);
  margin-bottom: 10px;
}
.hero h1 { margin: 0 0 8px; font-size: 25px; line-height: 1.3; }
.hero p { margin: 0 0 14px; color: #cbd5e1; font-size: 14.5px; }
.cmd-box {
  background: rgba(15, 23, 42, 0.58);
  border: 1px solid rgba(148, 163, 184, 0.35);
  border-radius: 10px;
  padding: 10px 14px;
  font-family: Consolas, "Cascadia Code", monospace;
  font-size: 12.5px;
  color: #e2e8f0;
  overflow-x: auto;
}
.kpi-grid {
  display: grid;
  grid-template-columns: repeat(auto-fit, minmax(210px, 1fr));
  gap: 14px;
  margin-bottom: 22px;
}
.kpi-card {
  background: var(--card);
  border: 1px solid var(--border);
  border-top: 4px solid var(--accent);
  border-radius: 12px;
  padding: 14px 16px;
  box-shadow: var(--shadow);
}
.kpi-label { font-size: 12px; color: var(--muted); font-weight: 700; }
.kpi-val { font-size: 20px; font-weight: 800; color: var(--ink); margin: 4px 0 2px; }
.kpi-note { font-size: 12px; color: var(--muted); }
.section {
  background: var(--card);
  border: 1px solid var(--border);
  border-radius: 14px;
  padding: 22px 24px;
  margin-bottom: 20px;
  box-shadow: var(--shadow);
}
.section h2 {
  margin: 0 0 14px;
  font-size: 18px;
  color: #0f172a;
  padding-bottom: 8px;
  border-bottom: 2px solid #e2e8f0;
}
.concept-grid {
  display: grid;
  grid-template-columns: repeat(auto-fit, minmax(260px, 1fr));
  gap: 12px;
}
.concept-card {
  background: #f8fafc;
  border: 1px solid var(--border);
  border-left: 4px solid var(--blue);
  border-radius: 10px;
  padding: 12px 14px;
}
.concept-card strong { display: block; color: var(--blue); margin-bottom: 4px; font-size: 14px; }
.figure-card {
  margin: 0 0 18px;
  background: #f8fafc;
  border: 1px solid var(--border);
  border-radius: 12px;
  padding: 14px;
}
.figure-card:last-child { margin-bottom: 0; }
.figure-head {
  display: flex;
  justify-content: space-between;
  align-items: center;
  gap: 8px;
  margin-bottom: 10px;
  flex-wrap: wrap;
}
.figure-head h3 { margin: 0; font-size: 15.5px; color: var(--ink); }
.figure-head a {
  font-size: 12px;
  color: var(--accent);
  text-decoration: none;
  font-weight: 700;
  background: var(--accent-soft);
  padding: 4px 10px;
  border-radius: 999px;
}
.figure-card img {
  width: 100%;
  height: auto;
  display: block;
  border-radius: 8px;
  border: 1px solid #cbd5e1;
  background: #fff;
}
.figure-caption { margin: 10px 2px 0; color: #334155; font-size: 13.5px; }
.table-wrap { overflow-x: auto; }
table { width: 100%; border-collapse: collapse; font-size: 13px; }
th, td { padding: 9px 10px; border: 1px solid #cbd5e1; text-align: center; }
th { background: #1e293b; color: #fff; font-weight: 700; white-space: nowrap; }
tbody tr:nth-child(even) { background: #f8fafc; }
tbody td:first-child { font-weight: 700; text-align: left; }
ul.clean-list { margin: 0; padding-left: 20px; }
ul.clean-list li { margin-bottom: 6px; }
.qa-item {
  border: 1px solid var(--border);
  border-radius: 10px;
  padding: 12px 15px;
  margin-bottom: 10px;
  background: #f8fafc;
}
.qa-item:last-child { margin-bottom: 0; }
.qa-q { font-weight: 700; color: #0f766e; margin-bottom: 5px; }
.qa-a { color: #1e293b; font-size: 13.8px; }
.callout-warn {
  background: var(--warn-bg);
  border: 1px solid #fcd34d;
  border-left: 5px solid var(--warn-bd);
  border-radius: 10px;
  padding: 14px 16px;
}
.callout-warn ul { margin: 6px 0 0; padding-left: 20px; }
.index-grid {
  display: grid;
  grid-template-columns: repeat(auto-fit, minmax(340px, 1fr));
  gap: 18px;
}
.idx-card {
  background: var(--card);
  border: 1px solid var(--border);
  border-radius: 14px;
  overflow: hidden;
  box-shadow: var(--shadow);
  display: flex;
  flex-direction: column;
  transition: transform 0.14s ease, box-shadow 0.14s ease;
}
.idx-card:hover { transform: translateY(-2px); box-shadow: 0 10px 24px rgba(15, 23, 42, 0.10); }
.idx-thumb {
  display: block;
  background: #fff;
  border-bottom: 1px solid var(--border);
  aspect-ratio: 16 / 9;
  overflow: hidden;
}
.idx-thumb img { width: 100%; height: 100%; object-fit: contain; background: #fff; }
.idx-body { padding: 14px 16px 16px; flex: 1; display: flex; flex-direction: column; gap: 8px; }
.idx-stage {
  display: inline-block;
  font-size: 11px;
  font-weight: 700;
  color: var(--blue);
  background: var(--blue-soft);
  padding: 2px 9px;
  border-radius: 999px;
  width: fit-content;
}
.idx-body h3 { margin: 0; font-size: 16px; }
.idx-body p { margin: 0; color: var(--muted); font-size: 13px; flex: 1; }
.idx-kpi {
  font-size: 12px;
  color: #0f766e;
  background: var(--accent-soft);
  border-radius: 8px;
  padding: 6px 10px;
  font-weight: 700;
}
.idx-actions { display: flex; gap: 8px; margin-top: 4px; }
.btn {
  display: inline-block;
  padding: 7px 13px;
  border-radius: 8px;
  text-decoration: none;
  font-size: 12.5px;
  font-weight: 700;
}
.btn-primary { background: var(--accent); color: #fff; }
.btn-secondary { background: #e2e8f0; color: #0f172a; }
.footer { text-align: center; color: #64748b; font-size: 12px; margin-top: 28px; }
"""


def _esc(text: object) -> str:
    """Escape text safely for HTML5 element content and attributes."""
    return html.escape(str(text), quote=True)


def _safe_url(url: object) -> str:
    """Reject unsafe URL schemes (javascript/vbscript/data) and HTML-escape attribute value."""
    raw = str(url).strip()
    compact = "".join(ch for ch in raw if ord(ch) > 32).lower()
    if compact.startswith(("javascript:", "vbscript:", "data:")):
        return "#"
    return html.escape(raw, quote=True)


class BenchmarkHtmlReportBuilder:
    """Builder for self-contained offline HTML guides referencing relative PNG dashboards."""

    def __init__(self, project_name: str = "WHT-HTO v3.31.0") -> None:
        """Initialize the HTML guide builder.

        Args:
            project_name: Display name shown in the top header and footer.
        """
        self.project_name = project_name

    @staticmethod
    def _verify_relative_asset(base_dir: Path, rel_path: str) -> None:
        target = (base_dir / rel_path).resolve()
        if not target.exists():
            raise FileNotFoundError(
                f"Linked asset not found: {rel_path} (resolved: {target})"
            )

    def render_report(
        self,
        out_path: str | Path,
        spec: BenchmarkReportSpec,
        verify_assets: bool = True,
    ) -> Path:
        """Render a single benchmark explanation HTML guide with linked PNG figures.

        Args:
            out_path: Destination HTML file path (written as UTF-8 without BOM).
            spec: Structured report specification containing text, tables, Q&A, and PNG links.
            verify_assets: When ``True``, raises ``FileNotFoundError`` if any linked PNG is missing.

        Returns:
            Resolved output ``Path`` of the saved HTML file.
        """
        out = Path(out_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        if verify_assets:
            for fig in spec.figures:
                self._verify_relative_asset(out.parent, fig.rel_src)

        nav_html = "".join(
            f'<a href="{_safe_url(href)}">{_esc(label)}</a>' for label, href in spec.nav_links
        )
        purpose_html = "".join(f"<p>{_esc(p)}</p>" for p in spec.purpose_paragraphs)
        kpi_html = "".join(
            f'<div class="kpi-card">'
            f'<div class="kpi-label">{_esc(label)}</div>'
            f'<div class="kpi-val">{_esc(val)}</div>'
            f'<div class="kpi-note">{_esc(note)}</div>'
            f"</div>"
            for label, val, note in spec.kpi_cards
        )
        concept_html = "".join(
            f'<div class="concept-card"><strong>{_esc(term)}</strong><span>{_esc(desc)}</span></div>'
            for term, desc in spec.key_concepts
        )
        fig_html = "".join(
            f'<div class="figure-card">'
            f'<div class="figure-head">'
            f"<h3>{_esc(fig.title)}</h3>"
            f'<a href="{_safe_url(fig.rel_src)}" target="_blank" rel="noopener">원본 PNG 열기 ↗</a>'
            f"</div>"
            f'<a href="{_safe_url(fig.rel_src)}" target="_blank" rel="noopener">'
            f'<img src="{_safe_url(fig.rel_src)}" alt="{_esc(fig.title)}" loading="lazy">'
            f"</a>"
            f'<p class="figure-caption">{_esc(fig.caption)}</p>'
            f"</div>"
            for fig in spec.figures
        )
        th_html = "".join(f"<th>{_esc(h)}</th>" for h in spec.table_headers)
        tr_html = "".join(
            "<tr>" + "".join(f"<td>{_esc(cell)}</td>" for cell in row) + "</tr>"
            for row in spec.table_rows
        )
        extra_tables_html = ""
        for t_title, t_headers, t_rows in spec.extra_tables:
            e_th = "".join(f"<th>{_esc(h)}</th>" for h in t_headers)
            e_tr = "".join(
                "<tr>" + "".join(f"<td>{_esc(cell)}</td>" for cell in row) + "</tr>"
                for row in t_rows
            )
            extra_tables_html += (
                '<section class="section">'
                f"<h2>{_esc(t_title)}</h2>"
                '<div class="table-wrap">'
                f"<table><thead><tr>{e_th}</tr></thead><tbody>{e_tr}</tbody></table>"
                "</div></section>"
            )
        how_html = "".join(f"<li>{_esc(item)}</li>" for item in spec.how_to_read)
        qa_html = "".join(
            f'<div class="qa-item">'
            f'<div class="qa-q">Q. {_esc(item.question)}</div>'
            f'<div class="qa-a">A. {_esc(item.answer)}</div>'
            f"</div>"
            for item in spec.qa_items
        )
        caveat_html = ""
        if spec.caveats:
            c_items = "".join(f"<li>{_esc(c)}</li>" for c in spec.caveats)
            caveat_html = (
                '<section class="section">'
                "<h2>한계 및 참고 사항 (정직한 검증 메모)</h2>"
                f'<div class="callout-warn"><ul>{c_items}</ul></div>'
                "</section>"
            )

        doc = f"""<!DOCTYPE html>
<html lang="ko">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1.0">
  <title>{_esc(spec.benchmark_id)} — {_esc(spec.title)} | {_esc(self.project_name)}</title>
  <style>{_BASE_CSS}</style>
</head>
<body>
  <header class="topbar">
    <div class="topbar-inner">
      <div class="brand"><span>{_esc(self.project_name)}</span> · 벤치마크 해설 가이드</div>
      <nav class="nav-links">{nav_html}</nav>
    </div>
  </header>
  <main class="container">
    <section class="hero">
      <div class="badge">{_esc(spec.stage_label)} · {_esc(spec.benchmark_id)}</div>
      <h1>{_esc(spec.title)}</h1>
      <p>{_esc(spec.subtitle)}</p>
      <div class="cmd-box"><strong>실행 스크립트:</strong> {_esc(spec.script_rel_path)}<br><strong>재현 명령:</strong> {_esc(spec.run_command)}</div>
    </section>

    <section class="kpi-grid">{kpi_html}</section>

    <section class="section">
      <h2>1. 이 예제에서 하려는 일</h2>
      {purpose_html}
    </section>

    <section class="section">
      <h2>2. 핵심 용어 쉽게 이해하기</h2>
      <div class="concept-grid">{concept_html}</div>
    </section>

    <section class="section">
      <h2>3. 결과 그림 (PNG 클릭 시 원본 크기 보기)</h2>
      {fig_html}
    </section>

    {extra_tables_html}

    <section class="section">
      <h2>4. {_esc(spec.table_title)}</h2>
      <div class="table-wrap">
        <table>
          <thead><tr>{th_html}</tr></thead>
          <tbody>{tr_html}</tbody>
        </table>
      </div>
    </section>

    <section class="section">
      <h2>5. 그림과 표를 읽는 법</h2>
      <ul class="clean-list">{how_html}</ul>
    </section>

    <section class="section">
      <h2>6. 자주 묻는 질문 (Q&amp;A)</h2>
      {qa_html}
    </section>

    {caveat_html}

    <div class="footer">{_esc(self.project_name)} · 오프라인 PNG 연동 해설 문서 (단위계: mm - N - s - MPa - tonne · FP64)</div>
  </main>
</body>
</html>
"""
        out.write_text(doc, encoding="utf-8")
        return out

    def render_index(
        self,
        out_path: str | Path,
        entries: list[dict[str, Any]],
        subtitle: str = (
            "Quickstart + Stage 0(H01~H17) + Stage P(P01~P12) + Stage 1(S01~S15) "
            "+ Stage 2(D01~D07) + Stage T(T01~T06 · Track 비교) 오프라인 해설 포털"
        ),
        verify_assets: bool = True,
    ) -> Path:
        """Render the master portal ``index.html`` linking all benchmark HTML guides and PNGs.

        Args:
            out_path: Destination ``index.html`` path.
            entries: List of dicts with keys ``id``, ``stage``, ``title``, ``summary``,
                ``kpi``, ``guide_href``, ``png_src``.
            subtitle: Portal description beneath the main heading.
            verify_assets: When ``True``, verifies each thumbnail PNG and guide HTML exists.

        Returns:
            Resolved output ``Path`` of the saved ``index.html``.
        """
        out = Path(out_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        if verify_assets:
            for item in entries:
                self._verify_relative_asset(out.parent, str(item["png_src"]))
                self._verify_relative_asset(out.parent, str(item["guide_href"]))

        cards_html = "".join(
            f'<article class="idx-card">'
            f'<a class="idx-thumb" href="{_safe_url(item["guide_href"])}">'
            f'<img src="{_safe_url(item["png_src"])}" alt="{_esc(item["id"])} 미리보기" loading="lazy">'
            f"</a>"
            f'<div class="idx-body">'
            f'<span class="idx-stage">{_esc(item["stage"])} · {_esc(item["id"])}</span>'
            f'<h3>{_esc(item["title"])}</h3>'
            f'<p>{_esc(item["summary"])}</p>'
            f'<div class="idx-kpi">{_esc(item["kpi"])}</div>'
            f'<div class="idx-actions">'
            f'<a class="btn btn-primary" href="{_safe_url(item["guide_href"])}">설명 HTML 보기</a>'
            f'<a class="btn btn-secondary" href="{_safe_url(item["png_src"])}" target="_blank" rel="noopener">원본 PNG</a>'
            f"</div>"
            f"</div>"
            f"</article>"
            for item in entries
        )

        n_entries = len(entries)
        total_html = n_entries + 1
        doc = f"""<!DOCTYPE html>
<html lang="ko">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1.0">
  <title>전체 벤치마크 해설 가이드 | {_esc(self.project_name)}</title>
  <style>{_BASE_CSS}</style>
</head>
<body>
  <header class="topbar">
    <div class="topbar-inner">
      <div class="brand"><span>{_esc(self.project_name)}</span> · 전 {n_entries}종 예제 해설 포털</div>
      <nav class="nav-links">
        <a href="quickstart/quickstart_guide.html">Quickstart</a>
        <a href="stage0/h17_to_accel_3layer_guide.html">Stage 0 (H01~H17)</a>
        <a href="stage_p/p01_cantilever_sizing_guide.html">Stage P (P01~P12)</a>
        <a href="stage1/s01_cantilever_guide.html">Stage 1 (S01~S15)</a>
        <a href="stage2/d01_eigenfreq_frf_guide.html">Stage 2 (D01~D07)</a>
        <a href="stage_t/cold_rb_to_vs_fem_guide.html">Stage T (T01~T06 · Track 비교)</a>
      </nav>
    </div>
  </header>
  <main class="container">
    <section class="hero">
      <div class="badge">OFFLINE PORTAL · {n_entries}개 예제 PNG 연동 ({total_html} HTML)</div>
      <h1>{_esc(self.project_name)} 벤치마크 친절 해설 포털</h1>
      <p>{_esc(subtitle)}</p>
      <div class="cmd-box"><strong>일괄 재생성:</strong> $env:MPLBACKEND="Agg"; uv run python examples/benchmark_guides.py</div>
    </section>

    <section class="index-grid">{cards_html}</section>

    <div class="footer">{_esc(self.project_name)} · 모든 수치는 실제 Python/Warp/NLopt/Kratos 10.4.4 솔버 결과 JSON에서 자동 주입됩니다.</div>
  </main>
</body>
</html>
"""
        out.write_text(doc, encoding="utf-8")
        return out
