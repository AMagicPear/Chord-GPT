#!/usr/bin/env python3
"""Pre-render LaTeX formulas in docs/index.html into deduplicated inline SVGs.

Requires `pdflatex` and `dvisvgm` (TeX Live / MacTeX).
Replaces `<!-- math:KEY -->...<!-- /math:KEY -->` and `<!-- math:defs -->...<!-- /math:defs -->`
blocks in place so docs/index.html stays single-file with zero runtime JS or CDN dependencies.
"""

from __future__ import annotations

import hashlib
import os
import re
import subprocess
import tempfile
from pathlib import Path

SCALE_INLINE = 0.108  # 10pt TeX -> ~1.08em (matches SF Pro / PingFang SC x-height)
SCALE_DISPLAY = 0.115

# Each entry: key -> (latex, mode, aria_label, extra_opts)
# mode: "inline" | "display" | "svg_nested"
FORMULAS: dict[str, tuple[str, str, str, dict]] = {
    "hero_eq": (
        r"f(\rho_k H) = \rho_k f(H)",
        "svg_nested",
        "f(ρ_k H) = ρ_k f(H)",
        {"cx": 180.0, "cy": 170.0, "scale_px": 1.65, "cls": "ctr-math"},
    ),
    "mini_err": (
        r"< 8.4 \times 10^{-7}",
        "svg_nested",
        "小于 8.4 × 10^-7",
        {"cx": 120.0, "cy": 112.0, "scale_px": 2.15, "cls": "mini-math"},
    ),
    "c12_group": (
        r"C_{12} = (\mathbb{Z}_{12}, +)",
        "inline",
        "C_12 = (Z_12, +)",
        {},
    ),
    "mod12": (
        r"(+k) \bmod 12",
        "inline",
        "(+k) mod 12",
        {},
    ),
    "tensor_h": (
        r"H \in \mathbb{R}^{B \times T \times 12 \times D}",
        "inline",
        "H in R^(B × T × 12 × D)",
        {},
    ),
    "equiv_display": (
        r"f(\rho_k H) = \rho_k f(H),\qquad \forall k \in \{0, \dots, 11\}",
        "display",
        "f(ρ_k H) = ρ_k f(H) for all k in {0, ..., 11}",
        {"scale": 0.095},
    ),
    "rho_k": (
        r"\rho_k",
        "inline",
        "ρ_k",
        {},
    ),
    "err_val": (
        r"8.4 \times 10^{-7}",
        "inline",
        "8.4 × 10^-7",
        {},
    ),
    "attn_display": (
        r"\langle Q_t, K_s \rangle = \sum_{p=0}^{11} \langle \operatorname{RoPE}(q_{t,p}),\, \operatorname{RoPE}(k_{s,p}) \rangle",
        "display",
        "⟨Q_t, K_s⟩ = sum_{p=0}^{11} ⟨RoPE(q_{t,p}), RoPE(k_{s,p})⟩",
        {"scale": 0.115},
    ),
    "r12d": (
        r"\mathbb{R}^{12 \times D}",
        "inline",
        "R^(12 × D)",
        {},
    ),
    "delta_7": (
        r"\Delta = 7",
        "inline",
        "Δ = 7",
        {},
    ),
    "delta_43": (
        r"\Delta = 4, 3",
        "inline",
        "Δ = 4, 3",
        {},
    ),
    "delta_1": (
        r"\Delta = 1",
        "inline",
        "Δ = 1",
        {},
    ),
    "meter_display": (
        r"n(q) = n_k + (q - q_k) \cdot \frac{d_k}{4}",
        "display",
        "n(q) = n_k + (q - q_k) · (d_k / 4)",
        {"scale": 0.115},
    ),
    "dfiber": (
        r"d_{\mathrm{fiber}} \in \{24, 48, 72, 96, 128, 160, 256\}",
        "inline",
        "d_fiber in {24, 48, 72, 96, 128, 160, 256}",
        {},
    ),
    "log3": (
        r"\log 3",
        "inline",
        "log 3",
        {},
    ),
}


def compile_batch(formulas: dict[str, tuple[str, str, str, dict]]) -> dict[str, dict]:
    """Compile all formulas in a single pdflatex + dvisvgm pass for speed and consistent baseline."""
    keys = list(formulas.keys())
    pages = [r"\noindent\rule{10pt}{0.2pt}"]
    for k in keys:
        latex, mode, _, _ = formulas[k]
        if mode == "display":
            pages.append(r"\noindent$\displaystyle " + latex + "$")
        else:
            pages.append(r"\noindent$" + latex + "$")

    tex_src = (
        r"\documentclass[10pt]{article}" "\n"
        r"\usepackage{amsmath,amssymb}" "\n"
        r"\pagestyle{empty}" "\n"
        r"\begin{document}" "\n"
        + "\n\\newpage\n".join(pages)
        + "\n\\end{document}\n"
    )

    with tempfile.TemporaryDirectory() as tmpdir:
        tex_path = os.path.join(tmpdir, "batch.tex")
        with open(tex_path, "w", encoding="utf-8") as f:
            f.write(tex_src)

        res = subprocess.run(
            ["pdflatex", "-interaction=nonstopmode", "-output-format=dvi", "batch.tex"],
            cwd=tmpdir,
            capture_output=True,
            text=True,
        )
        if res.returncode != 0:
            raise RuntimeError(f"pdflatex failed:\n{res.stdout}\n{res.stderr}")

        n_pages = len(pages)
        res2 = subprocess.run(
            [
                "dvisvgm",
                "--no-fonts",
                "--exact-bbox",
                "--precision=2",
                f"--page=1-{n_pages}",
                "-o",
                "p-%p.svg",
                "batch.dvi",
            ],
            cwd=tmpdir,
            capture_output=True,
            text=True,
        )
        if res2.returncode != 0:
            raise RuntimeError(f"dvisvgm failed:\n{res2.stdout}\n{res2.stderr}")

        # Page 1 is the 0.2pt rule resting on the exact TeX baseline.
        # dvisvgm pads filenames with leading zeros when n_pages >= 10.
        pad = len(str(n_pages))
        svg_ref = Path(tmpdir, f"p-{1:0{pad}d}.svg").read_text(encoding="utf-8")
        vb_ref = [float(x) for x in re.search(r"viewBox='([^']+)'", svg_ref).group(1).split()]
        y_base = vb_ref[1] + vb_ref[3]

        results: dict[str, dict] = {}
        for idx, k in enumerate(keys, start=2):
            svg_raw = Path(tmpdir, f"p-{idx:0{pad}d}.svg").read_text(encoding="utf-8")
            vb = [float(x) for x in re.search(r"viewBox='([^']+)'", svg_raw).group(1).split()]
            defs_m = re.search(r"<defs>(.*?)</defs>", svg_raw, re.S)
            defs_body = defs_m.group(1) if defs_m else ""
            g_m = re.search(r"<g id='page\d+'>(.*?)</g>", svg_raw, re.S)
            g_body = g_m.group(1).strip() if g_m else ""
            results[k] = {
                "vb": vb,
                "depth_pt": (vb[1] + vb[3]) - y_base,
                "defs": defs_body,
                "body": g_body,
            }
        return results


def build_deduped_svgs(
    formulas: dict[str, tuple[str, str, str, dict]],
    compiled: dict[str, dict],
) -> tuple[str, dict[str, str]]:
    """Deduplicate glyph <path> definitions across all formulas and format final SVG tags."""
    path_to_id: dict[str, str] = {}
    ordered_defs: list[tuple[str, str]] = []
    rendered: dict[str, str] = {}

    for key, (_, mode, aria, opts) in formulas.items():
        item = compiled[key]
        local_map: dict[str, str] = {}
        for m in re.finditer(r"<path id='([^']+)' d='([^']+)'/>", item["defs"]):
            old_id, d_attr = m.group(1), m.group(2)
            if d_attr not in path_to_id:
                digest = hashlib.sha1(d_attr.encode("utf-8")).hexdigest()[:6]
                new_id = f"m-{digest}"
                path_to_id[d_attr] = new_id
                ordered_defs.append((new_id, d_attr))
            local_map[old_id] = path_to_id[d_attr]

        def repl_href(match: re.Match) -> str:
            old_id = match.group(1)
            return f'href="#{local_map[old_id]}"'

        body = re.sub(r"xlink:href='#([^']+)'", repl_href, item["body"])
        body = body.replace("'", '"')
        body = re.sub(r"\s*\n\s*", "", body)

        vb_x, vb_y, vb_w, vb_h = item["vb"]
        vb_str = f"{vb_x:.2f} {vb_y:.2f} {vb_w:.2f} {vb_h:.2f}"
        aria_esc = aria.replace('"', "&quot;")

        if mode == "inline":
            sc = opts.get("scale", SCALE_INLINE)
            w_em = vb_w * sc
            h_em = vb_h * sc
            va_em = -item["depth_pt"] * sc
            style = f"width:{w_em:.3f}em;height:{h_em:.3f}em;vertical-align:{va_em:.3f}em"
            rendered[key] = (
                f'<svg class="math-i" viewBox="{vb_str}" style="{style}" '
                f'role="img" aria-label="{aria_esc}">{body}</svg>'
            )
        elif mode == "display":
            sc = opts.get("scale", SCALE_DISPLAY)
            w_em = vb_w * sc
            style = f"width:{w_em:.3f}em"
            rendered[key] = (
                f'<svg class="math-d" viewBox="{vb_str}" style="{style}" '
                f'role="img" aria-label="{aria_esc}">{body}</svg>'
            )
        elif mode == "svg_nested":
            sc = opts["scale_px"]
            w_px = vb_w * sc
            h_px = vb_h * sc
            x_px = opts["cx"] - w_px / 2.0
            y_px = opts["cy"] - h_px / 2.0
            cls = opts.get("cls", "")
            rendered[key] = (
                f'<svg class="{cls}" x="{x_px:.2f}" y="{y_px:.2f}" '
                f'width="{w_px:.2f}" height="{h_px:.2f}" viewBox="{vb_str}" '
                f'aria-label="{aria_esc}">{body}</svg>'
            )
        else:
            raise ValueError(f"Unknown mode: {mode}")

    defs_paths = "".join(f'<path id="{pid}" d="{d}"/>' for pid, d in ordered_defs)
    defs_svg = (
        '<svg id="math-defs" aria-hidden="true" '
        'style="position:absolute;width:0;height:0;overflow:hidden">'
        f"<defs>{defs_paths}</defs></svg>"
    )
    return defs_svg, rendered


def update_html(html_path: Path) -> None:
    html = html_path.read_text(encoding="utf-8")
    compiled = compile_batch(FORMULAS)
    defs_svg, rendered = build_deduped_svgs(FORMULAS, compiled)

    for key, svg_markup in rendered.items():
        pattern = re.compile(
            rf"(<!-- math:{re.escape(key)} -->).*?(<!-- /math:{re.escape(key)} -->)",
            re.S,
        )
        if not pattern.search(html):
            raise KeyError(f"Marker <!-- math:{key} --> not found in {html_path}")
        html = pattern.sub(rf"\1{svg_markup}\2", html, count=1)

    defs_pat = re.compile(r"(<!-- math:defs -->).*?(<!-- /math:defs -->)", re.S)
    if not defs_pat.search(html):
        raise KeyError(f"Marker <!-- math:defs --> not found in {html_path}")
    html = defs_pat.sub(rf"\1{defs_svg}\2", html, count=1)

    html_path.write_text(html, encoding="utf-8")
    print(f"Updated {html_path}: {len(rendered)} formulas, {len(defs_svg)} B shared defs")


if __name__ == "__main__":
    default_html = Path(__file__).resolve().parent.parent / "docs" / "index.html"
    update_html(default_html)
