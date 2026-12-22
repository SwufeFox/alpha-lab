"""Unit and property tests for XML parser hardening in scripts/xbrl_tag_factory.py."""

from __future__ import annotations

import importlib.util
import sys
import tempfile
from pathlib import Path

import pytest
from hypothesis import given, settings, strategies as st
from lxml import etree

_SCRIPT_PATH = Path(__file__).resolve().parents[2] / "scripts" / "xbrl_tag_factory.py"


def _load_xbrl_tag_factory():
    module_name = "xbrl_tag_factory_under_test"
    if module_name in sys.modules:
        return sys.modules[module_name]
    spec = importlib.util.spec_from_file_location(module_name, _SCRIPT_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module


xbrl_tag_factory = _load_xbrl_tag_factory()
parse_instance_tags_xml = xbrl_tag_factory.parse_instance_tags_xml


def test_parse_instance_tags_xml_blocks_external_parameter_entity_xxe(tmp_path: Path):
    """External parameter entities in DOCTYPE must not load local files."""
    dtd_path = tmp_path / "canary.dtd"
    xml_path = tmp_path / "filing.xml"

    dtd_path.write_text('<!ENTITY marker "INERT_LOCAL_FILE_CANARY">\n', encoding="utf-8")
    xml_path.write_text(
        f'<?xml version="1.0"?>\n<!DOCTYPE x [<!ENTITY % pe SYSTEM "file://{dtd_path}"> %pe;]>\n'
        '<xbrli:xbrl xmlns:xbrli="http://www.xbrl.org/2003/instance" '
        'xmlns:ix="http://www.xbrl.org/2013/inlineXBRL">\n'
        '  <ix:nonFraction name="us-gaap:&marker;">100</ix:nonFraction>\n'
        '</xbrli:xbrl>\n',
        encoding="utf-8",
    )

    tags, infos = parse_instance_tags_xml(xml_path)
    assert "us-gaap:INERT_LOCAL_FILE_CANARY" not in tags
    assert all("INERT_LOCAL_FILE_CANARY" not in t for t in tags)
    assert all("INERT_LOCAL_FILE_CANARY" not in t for t in infos)


def test_parse_instance_tags_xml_blocks_external_general_entity_in_text(
    tmp_path: Path,
):
    """External general entities in element text must not load local files or crash."""
    secret_path = tmp_path / "secret.txt"
    xml_path = tmp_path / "general_xxe_text.xml"

    secret_path.write_text("LOCAL_SECRET_PAYLOAD", encoding="utf-8")
    xml_path.write_text(
        f'<?xml version="1.0"?>\n<!DOCTYPE x [<!ENTITY ext SYSTEM "file://{secret_path}">]>\n'
        '<xbrli:xbrl xmlns:xbrli="http://www.xbrl.org/2003/instance" '
        'xmlns:us-gaap="http://fasb.org/us-gaap/2024">\n'
        '  <us-gaap:Assets contextRef="c1">&ext;</us-gaap:Assets>\n'
        '</xbrli:xbrl>\n',
        encoding="utf-8",
    )

    tags, infos = parse_instance_tags_xml(xml_path)
    assert "us-gaap:Assets" in tags
    assert infos["us-gaap:Assets"].is_extension is False
    assert all("LOCAL_SECRET_PAYLOAD" not in t for t in tags)


def test_parse_instance_tags_xml_rejects_external_general_entity_in_attribute(
    tmp_path: Path,
):
    """External general entities referenced in attributes are rejected by the XML parser."""
    secret_path = tmp_path / "secret.txt"
    xml_path = tmp_path / "general_xxe_attr.xml"

    secret_path.write_text("LOCAL_SECRET_PAYLOAD", encoding="utf-8")
    xml_path.write_text(
        f'<?xml version="1.0"?>\n<!DOCTYPE x [<!ENTITY ext SYSTEM "file://{secret_path}">]>\n'
        '<xbrli:xbrl xmlns:xbrli="http://www.xbrl.org/2003/instance" '
        'xmlns:ix="http://www.xbrl.org/2013/inlineXBRL">\n'
        '  <ix:nonFraction name="us-gaap:&ext;">42</ix:nonFraction>\n'
        '</xbrli:xbrl>\n',
        encoding="utf-8",
    )

    with pytest.raises(etree.XMLSyntaxError):
        parse_instance_tags_xml(xml_path)


def test_parse_instance_tags_xml_blocks_billion_laughs_entity_expansion(tmp_path: Path):
    """Billion-laughs entity expansion bombs are blocked when huge_tree=False."""
    xml_path = tmp_path / "billion_laughs.xml"
    xml_path.write_text(
        '<?xml version="1.0"?>\n'
        '<!DOCTYPE lolz [\n'
        '  <!ENTITY lol "lol">\n'
        '  <!ENTITY lol2 "&lol;&lol;&lol;&lol;&lol;&lol;&lol;&lol;&lol;&lol;">\n'
        '  <!ENTITY lol3 "&lol2;&lol2;&lol2;&lol2;&lol2;&lol2;&lol2;&lol2;&lol2;&lol2;">\n'
        '  <!ENTITY lol4 "&lol3;&lol3;&lol3;&lol3;&lol3;&lol3;&lol3;&lol3;&lol3;&lol3;">\n'
        '  <!ENTITY lol5 "&lol4;&lol4;&lol4;&lol4;&lol4;&lol4;&lol4;&lol4;&lol4;&lol4;">\n'
        '  <!ENTITY lol6 "&lol5;&lol5;&lol5;&lol5;&lol5;&lol5;&lol5;&lol5;&lol5;&lol5;">\n'
        '  <!ENTITY lol7 "&lol6;&lol6;&lol6;&lol6;&lol6;&lol6;&lol6;&lol6;&lol6;&lol6;">\n'
        '  <!ENTITY lol8 "&lol7;&lol7;&lol7;&lol7;&lol7;&lol7;&lol7;&lol7;&lol7;&lol7;">\n'
        '  <!ENTITY lol9 "&lol8;&lol8;&lol8;&lol8;&lol8;&lol8;&lol8;&lol8;&lol8;&lol8;">\n'
        ']>\n'
        '<xbrli:xbrl xmlns:xbrli="http://www.xbrl.org/2003/instance" '
        'xmlns:ix="http://www.xbrl.org/2013/inlineXBRL">\n'
        '  <ix:nonFraction name="us-gaap:&lol9;">100</ix:nonFraction>\n'
        '</xbrli:xbrl>\n',
        encoding="utf-8",
    )

    with pytest.raises(etree.XMLSyntaxError):
        parse_instance_tags_xml(xml_path)


def test_parse_instance_tags_xml_traditional_xbrl(tmp_path: Path):
    """Traditional XBRL (.xml) extracts standard and extension facts and skips infrastructure."""
    xml_path = tmp_path / "traditional.xml"
    xml_path.write_text(
        '<?xml version="1.0" encoding="UTF-8"?>\n'
        '<xbrli:xbrl\n'
        '    xmlns:xbrli="http://www.xbrl.org/2003/instance"\n'
        '    xmlns:link="http://www.xbrl.org/2003/linkbase"\n'
        '    xmlns:us-gaap="http://fasb.org/us-gaap/2024"\n'
        '    xmlns:aapl="http://www.apple.com/2024">\n'
        '  <!-- infrastructure comment -->\n'
        '  <link:schemaRef href="aapl-2024.xsd"/>\n'
        '  <xbrli:context id="c1"/>\n'
        '  <us-gaap:Assets contextRef="c1">1000</us-gaap:Assets>\n'
        '  <us-gaap:Revenues contextRef="c1">500</us-gaap:Revenues>\n'
        '  <aapl:CustomMetric contextRef="c1">42</aapl:CustomMetric>\n'
        '  <us-gaap:Segment.domain contextRef="c1">ignored</us-gaap:Segment.domain>\n'
        '</xbrli:xbrl>\n',
        encoding="utf-8",
    )

    tags, infos = parse_instance_tags_xml(xml_path)
    assert tags == {"us-gaap:Assets", "us-gaap:Revenues", "aapl:CustomMetric"}
    assert infos["us-gaap:Assets"].is_extension is False
    assert infos["aapl:CustomMetric"].is_extension is True
    assert infos["aapl:CustomMetric"].prefix == "aapl"
    assert infos["aapl:CustomMetric"].local == "CustomMetric"


def test_parse_instance_tags_xml_inline_xbrl_with_html_doctype(tmp_path: Path):
    """Inline XBRL (.htm) with a harmless <!DOCTYPE html> still extracts facts."""
    htm_path = tmp_path / "inline.htm"
    htm_path.write_text(
        '<?xml version="1.0" encoding="UTF-8"?>\n'
        '<!DOCTYPE html>\n'
        '<html xmlns="http://www.w3.org/1999/xhtml"\n'
        '      xmlns:ix="http://www.xbrl.org/2013/inlineXBRL">\n'
        '  <head><title>10-K &amp; Filing</title></head>\n'
        '  <body>\n'
        '    <ix:nonNumeric name="dei:EntityRegistrantName">ACME Corp</ix:nonNumeric>\n'
        '    <ix:nonFraction name="us-gaap:Assets">12345</ix:nonFraction>\n'
        '    <ix:nonFraction name="acme:AdjustedEbitda">678</ix:nonFraction>\n'
        '    <ix:nonFraction name="xbrldi:explicitMember">ignored</ix:nonFraction>\n'
        '    <ix:nonFraction name="us-gaap:Region.typed">ignored</ix:nonFraction>\n'
        '  </body>\n'
        '</html>\n',
        encoding="utf-8",
    )

    tags, infos = parse_instance_tags_xml(htm_path)
    assert tags == {
        "dei:EntityRegistrantName",
        "us-gaap:Assets",
        "acme:AdjustedEbitda",
    }
    assert infos["dei:EntityRegistrantName"].is_extension is False
    assert infos["us-gaap:Assets"].is_extension is False
    assert infos["acme:AdjustedEbitda"].is_extension is True


@settings(max_examples=30, deadline=None)
@given(
    canary=st.text(
        alphabet="ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_",
        min_size=6,
        max_size=24,
    ),
    entity_name=st.from_regex(r"[a-z][a-z0-9]{2,10}", fullmatch=True),
)
def test_property_external_entity_canary_never_leaks(canary: str, entity_name: str):
    """Property test: no external parameter/general entity canary ever leaks into parsed tags."""
    with tempfile.TemporaryDirectory() as td:
        td_path = Path(td)
        dtd_path = td_path / "ext.dtd"
        xml_path = td_path / "filing.xml"

        dtd_path.write_text(f'<!ENTITY {entity_name} "{canary}">\n', encoding="utf-8")
        xml_path.write_text(
            f'<?xml version="1.0"?>\n'
            f'<!DOCTYPE x [<!ENTITY % pe SYSTEM "file://{dtd_path}"> %pe;]>\n'
            '<xbrli:xbrl xmlns:xbrli="http://www.xbrl.org/2003/instance" '
            'xmlns:ix="http://www.xbrl.org/2013/inlineXBRL">\n'
            f'  <ix:nonFraction name="us-gaap:&{entity_name};">100</ix:nonFraction>\n'
            '</xbrli:xbrl>\n',
            encoding="utf-8",
        )

        tags, infos = parse_instance_tags_xml(xml_path)
        assert f"us-gaap:{canary}" not in tags
        assert all(canary not in tag for tag in tags)
        assert all(canary not in tag for tag in infos)
