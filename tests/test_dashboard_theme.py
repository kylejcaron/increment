"""CSS-safe visual configuration and immutable caller-owned themes."""

import copy
import dataclasses
import pickle
import re
from html.parser import HTMLParser

import pytest

from increment.errors import InvalidRequestError

pytest.importorskip("coeftable")
pytest.importorskip("marimo")


@pytest.mark.parametrize(
    "category,values",
    [
        ("DashboardPalette", {"accent": "#fff; background:url(https://example.com)"}),
        ("DashboardPalette", {"text": "</style><script>evil()</script>"}),
        ("DashboardTypography", {"heading_font": "Georgia; } body { display:none"}),
        ("DashboardTypography", {"heading_font": '"Arial'}),
        ("DashboardTypography", {"body_font": "Arial,, sans-serif"}),
        ("DashboardTypography", {"body_size": float("nan")}),
        ("DashboardTypography", {"table_size": 10**400}),
        ("DashboardLayout", {"page_padding": -1}),
        ("DashboardLayout", {"dashboard_width": 10**400}),
        ("DashboardCharts", {"time_width": 0}),
        ("DashboardCharts", {"forest_height": True}),
        ("DashboardCharts", {"forest_width": 10**400}),
        ("DashboardPrint", {"min_font_size_pt": float("inf")}),
        ("DashboardTheme", {"light": {"accent": "#123456"}}),
    ],
)
def test_unusable_visual_configuration_has_portable_structured_refusal(category, values):
    import increment.dashboard as dashboard

    with pytest.raises(InvalidRequestError) as caught:
        getattr(dashboard, category)(**values)
    original = caught.value
    assert original.code == "dashboard.invalid_theme"
    for restored in (copy.deepcopy(original), pickle.loads(pickle.dumps(original))):
        assert restored.code == original.code
        assert restored.context == original.context
        with pytest.raises(TypeError):
            restored.context["field"] = "changed"  # ty: ignore[invalid-assignment]


def test_custom_preset_is_immutable_without_modifying_its_base():
    from increment.dashboard import MIDNIGHT, DashboardConfig

    original = MIDNIGHT.light.accent
    custom = dataclasses.replace(
        MIDNIGHT,
        name="Editorial",
        light=dataclasses.replace(MIDNIGHT.light, accent="#9b4d18"),
        typography=dataclasses.replace(MIDNIGHT.typography, heading_font="Arial, sans-serif"),
    )
    config = DashboardConfig(expected_allocation={"baseline": 7, "candidate": 3}, theme=custom)
    with pytest.raises(dataclasses.FrozenInstanceError):
        config.theme.light.accent = "#000000"  # ty: ignore[invalid-assignment]
    assert MIDNIGHT.light.accent == original
    assert copy.deepcopy(config.theme) == custom
    assert pickle.loads(pickle.dumps(config.theme)) == custom


def test_dashboard_rejects_unstructured_theme_before_source_access():
    from increment.dashboard import DashboardConfig

    with pytest.raises(InvalidRequestError) as caught:
        DashboardConfig(expected_allocation={"baseline": 7, "candidate": 3}, theme={})  # ty: ignore[invalid-argument-type]
    assert caught.value.code == "dashboard.invalid_theme"


def test_standalone_styles_refuse_unstructured_theme():
    from increment.dashboard import dashboard_styles

    with pytest.raises(InvalidRequestError) as caught:
        dashboard_styles(theme={})  # ty: ignore[invalid-argument-type]
    assert caught.value.code == "dashboard.invalid_theme"


class _BodyPalette(HTMLParser):
    def __init__(self):
        super().__init__()
        self.stack: list[tuple[str, str | None, str | None, bool]] = [("", None, None, False)]
        self.cells: list[tuple[str | None, str | None]] = []

    def handle_starttag(self, tag, attrs):
        _, foreground, background, in_body = self.stack[-1]
        attributes = dict(attrs)
        declarations = {}
        fill = None
        fill_important = False
        for declaration in (attributes.get("style") or "").split(";"):
            name, separator, value = declaration.partition(":")
            if separator:
                name, value = name.strip(), value.strip()
                declarations[name] = value
                if name in {"background", "background-color"}:
                    important = value.endswith("!important")
                    if important or not fill_important:
                        fill, fill_important = value, important
        ink = declarations.get("color")
        if ink and ink != "inherit":
            foreground = ink
        if fill and fill.removesuffix("!important").strip() not in {"transparent", "inherit"}:
            background = fill
        in_body = in_body or tag == "tbody"
        self.stack.append((tag, foreground, background, in_body))
        if tag == "td" and in_body:
            self.cells.append((foreground, background))

    def handle_endtag(self, tag):
        while len(self.stack) > 1:
            if self.stack.pop()[0] == tag:
                break


@pytest.mark.integration
def test_dashboard_tables_retain_light_and_dark_theme_bands():
    from css_inline import inline

    from increment.dashboard import MIDNIGHT, dashboard_styles, render_results
    from tests.dashboard_snapshots import snapshot as make_snapshot

    light = dataclasses.replace(MIDNIGHT.light, text="#f0f1f2", panel="#101112", band="#202122")
    dark = dataclasses.replace(MIDNIGHT.dark, text="#e1e8ed", panel="#0f1317", band="#20282f")
    theme = dataclasses.replace(MIDNIGHT, light=light, dark=dark)
    base = make_snapshot()
    configured = dataclasses.replace(base, config=dataclasses.replace(base.config, theme=theme))
    tables = render_results(configured).text
    styles = dashboard_styles(theme=theme).text

    for mode, palette in (("light", light), ("dark", dark)):
        markup = inline(
            f'<html data-theme="{mode}"><head>{styles}</head>'
            f'<body><main class="inc-dashboard-root">{tables}</main></body></html>',
            media_type="screen",
            resolve_css_variables=True,
        )
        native_tables = re.findall(
            r'<table\b[^>]*\bclass="[^"]*\bgt_table\b.*?</table>', markup, re.S
        )
        assert native_tables
        parsed = _BodyPalette()
        parsed.feed(" ".join(native_tables))

        def effective(value):
            return value.removesuffix("!important").strip() if value is not None else None

        assert parsed.cells
        assert {effective(foreground) for foreground, _ in parsed.cells} == {palette.text}
        assert {effective(background) for _, background in parsed.cells} == {
            palette.panel,
            palette.band,
        }
