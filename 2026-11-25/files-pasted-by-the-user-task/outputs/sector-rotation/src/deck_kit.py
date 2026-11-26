"""Reusable slide-building helpers for the redesigned presentation (python-pptx, native charts)."""
import copy
import datetime
from lxml import etree
from pptx import Presentation
from pptx.chart.data import CategoryChartData, XyChartData
from pptx.dml.color import RGBColor
from pptx.enum.chart import XL_CHART_TYPE, XL_LABEL_POSITION, XL_LEGEND_POSITION, XL_MARKER_STYLE, XL_TICK_LABEL_POSITION, XL_TICK_MARK
from pptx.enum.dml import MSO_LINE_DASH_STYLE, MSO_THEME_COLOR as TC
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.oxml.ns import qn
from pptx.util import Emu, Inches, Pt

W, H = 13.333, 7.5
HEAD, BODY = 'Georgia', 'Arial'
THEME = dict(dk1='12241F', lt1='FFFFFF', dk2='0F3D35', lt2='EEF4F1', accent1='D9701A', accent2='6D5BD0',
             accent3='0B8F77', accent4='5C6E69', accent5='33475B', accent6='CFDBD6', hlink='0B8F77', folHlink='5C6E69')
COLOR = dict(ink=TC.TEXT_1, white=TC.BACKGROUND_1, deep=TC.TEXT_2, mist=TC.BACKGROUND_2, lr=TC.ACCENT_1, mom=TC.ACCENT_2,
             risk=TC.ACCENT_3, market=TC.ACCENT_4, xgb=TC.ACCENT_5, hair=TC.ACCENT_6)
SCHEME = dict(ink='tx1', white='bg1', deep='tx2', mist='bg2', lr='accent1', mom='accent2', risk='accent3',
              market='accent4', xgb='accent5', hair='accent6')


def paint(target, name):
    target.theme_color = COLOR[name]


def fill(shape, name):
    if name is None:
        shape.fill.background()
    else:
        shape.fill.solid()
        paint(shape.fill.fore_color, name)


# ---------------------------------------------------------------- deck, theme and layouts
def new_deck():
    prs = Presentation()
    prs.slide_width, prs.slide_height = Inches(W), Inches(H)
    master = prs.slide_master
    part = next(r.target_part for r in master.part.rels.values() if r.reltype.endswith('/theme'))
    root = etree.fromstring(part.blob)
    a = '{http://schemas.openxmlformats.org/drawingml/2006/main}'
    root.set('name', 'Industry Rotation')
    scheme = root.find(f'.//{a}clrScheme')
    scheme.set('name', 'Industry Rotation')
    for child in scheme:
        key = etree.QName(child).localname
        for old in list(child):
            child.remove(old)
        etree.SubElement(child, f'{a}srgbClr').set('val', THEME[key])
    for tag, face in [('majorFont', HEAD), ('minorFont', BODY)]:
        root.find(f'.//{a}{tag}/{a}latin').set('typeface', face)
    part._blob = etree.tostring(root, xml_declaration=True, encoding='UTF-8', standalone=True)

    for shape in list(master.placeholders):
        if shape.placeholder_format.type not in (1, 2):  # keep title and body only
            shape._element.getparent().remove(shape._element)
    layouts = {l.name: l for l in prs.slide_layouts}
    content, cover = layouts['Title Only'], layouts['Title Slide']
    for layout in list(prs.slide_layouts):
        if layout not in (content, cover):
            prs.slide_layouts.remove(layout)
    for layout in (content, cover):
        for shape in list(layout.placeholders):
            if shape.placeholder_format.type in (13, 15, 16):  # number, footer, date
                shape._element.getparent().remove(shape._element)

    content.name = 'Content'
    _place_title(content.placeholders[0], .6, .58, 11.3, .9, 26, 'deep', MSO_ANCHOR.TOP)
    motif(content, 12.13, .52, .6, 'hair', 'lr')
    number_field(content, 'market')

    cover.name = 'Cover'
    cover.background.fill.solid()
    paint(cover.background.fill.fore_color, 'deep')
    _place_title(cover.placeholders[0], .75, 1.35, 6.1, 2.7, 40, 'white', MSO_ANCHOR.TOP)
    sub = cover.placeholders[1]
    sub.left, sub.top, sub.width, sub.height = Inches(.75), Inches(4.2), Inches(6.1), Inches(1.2)
    _level_style(sub, 18, 'hair', False, BODY_FONT='+mn-lt')
    sub.text_frame.margin_left = sub.text_frame.margin_top = 0
    return prs, content, cover


def _level_style(shape, size, color, bold, BODY_FONT):
    body = shape._element.txBody
    lst = body.find(qn('a:lstStyle'))
    for child in list(lst):
        lst.remove(child)
    xml = (f'<a:lvl1pPr xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main" marL="0" indent="0" algn="l">'
           f'<a:lnSpc><a:spcPct val="95000"/></a:lnSpc><a:buNone/><a:defRPr sz="{size * 100}" b="{int(bold)}">'
           f'<a:solidFill><a:schemeClr val="{SCHEME[color]}"/></a:solidFill><a:latin typeface="{BODY_FONT}"/></a:defRPr></a:lvl1pPr>')
    lst.append(etree.fromstring(xml))


def _place_title(shape, x, y, w, h, size, color, anchor):
    shape.left, shape.top, shape.width, shape.height = Inches(x), Inches(y), Inches(w), Inches(h)
    frame = shape.text_frame
    frame.vertical_anchor = anchor
    frame.margin_left = frame.margin_right = frame.margin_top = frame.margin_bottom = 0
    _level_style(shape, size, color, True, BODY_FONT='+mj-lt')


def number_field(layout, color):
    box = layout.shapes._spTree  # layouts expose no add_textbox; write the element directly
    xml = f'''<p:sp xmlns:p="http://schemas.openxmlformats.org/presentationml/2006/main" xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main">
<p:nvSpPr><p:cNvPr id="900" name="Slide number"/><p:cNvSpPr txBox="1"/><p:nvPr userDrawn="1"/></p:nvSpPr>
<p:spPr><a:xfrm><a:off x="{Inches(12.13)}" y="{Inches(7.04)}"/><a:ext cx="{Inches(.6)}" cy="{Inches(.25)}"/></a:xfrm><a:prstGeom prst="rect"><a:avLst/></a:prstGeom><a:noFill/></p:spPr>
<p:txBody><a:bodyPr wrap="square" lIns="0" tIns="0" rIns="0" bIns="0" anchor="ctr"/><a:lstStyle/><a:p><a:pPr algn="r"/><a:fld id="{{B6F15528-21DE-4FAA-801E-634DDDAF4B2B}}" type="slidenum"><a:rPr lang="en-US" sz="1000"><a:solidFill><a:schemeClr val="{SCHEME[color]}"/></a:solidFill></a:rPr><a:t>‹#›</a:t></a:fld></a:p></p:txBody></p:sp>'''
    box.append(etree.fromstring(xml))


def motif(layout, x, y, size, dim, lit, seed=(8, 17, 26, 31, 41)):
    """49 small squares with five lit: the project's decision in miniature."""
    step, side = size / 7, size / 7 * .72
    ns = 'xmlns:p="http://schemas.openxmlformats.org/presentationml/2006/main" xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main"'
    for i in range(49):
        color = lit if i in seed else dim
        xml = (f'<p:sp {ns}><p:nvSpPr><p:cNvPr id="{600 + i}" name="Motif {i + 1}"/><p:cNvSpPr/><p:nvPr userDrawn="1"/></p:nvSpPr><p:spPr>'
               f'<a:xfrm><a:off x="{Inches(x + (i % 7) * step)}" y="{Inches(y + (i // 7) * step)}"/><a:ext cx="{Inches(side)}" cy="{Inches(side)}"/></a:xfrm>'
               f'<a:prstGeom prst="rect"><a:avLst/></a:prstGeom><a:solidFill><a:schemeClr val="{SCHEME[color]}"/></a:solidFill><a:ln><a:noFill/></a:ln></p:spPr></p:sp>')
        layout.shapes._spTree.append(etree.fromstring(xml))


def add_sections(prs, sections):
    """sections: [(name, first_index, last_index)] zero-based inclusive."""
    ids = [e.get('id') for e in prs.slides._sldIdLst]
    p14 = 'http://schemas.microsoft.com/office/powerpoint/2010/main'
    body = ''.join(f'<p14:section name="{n}" id="{{0000000{k + 1}-0000-4000-8000-000000000000}}"><p14:sldIdLst>'
                   + ''.join(f'<p14:sldId id="{i}"/>' for i in ids[a:b + 1]) + '</p14:sldIdLst></p14:section>'
                   for k, (n, a, b) in enumerate(sections))
    xml = (f'<p:ext xmlns:p="http://schemas.openxmlformats.org/presentationml/2006/main" uri="{{521415D9-36F7-43E2-AB2F-B90AF26B5E84}}">'
           f'<p14:sectionLst xmlns:p14="{p14}">{body}</p14:sectionLst></p:ext>')
    root = prs.part._element
    ext = root.find(qn('p:extLst'))
    if ext is None:
        ext = etree.SubElement(root, qn('p:extLst'))
    ext.append(etree.fromstring(xml))


# ---------------------------------------------------------------- text and shapes
def write(frame, paragraphs, size=14, color='ink', bold=False, align=None, space=4, line=1.0, font=None):
    """paragraphs: str, or list of str / run lists [(text, {options})] / dict(runs=..., bullet=True, ...)."""
    if isinstance(paragraphs, str):
        paragraphs = [paragraphs]
    for i, item in enumerate(paragraphs):
        options = {}
        if isinstance(item, dict):
            options, item = item, item['runs']
        runs = [(item, {})] if isinstance(item, str) else item
        p = frame.paragraphs[0] if i == 0 else frame.add_paragraph()
        p.alignment = options.get('align', align)
        p.line_spacing = line
        p.space_after = Pt(options.get('space', space))
        if options.get('bullet'):
            pPr = p._p.get_or_add_pPr()
            pPr.set('marL', str(Inches(.2)))
            pPr.set('indent', str(-Inches(.2)))
            bu = etree.SubElement(pPr, qn('a:buFont'))
            bu.set('typeface', 'Arial')
            etree.SubElement(pPr, qn('a:buChar')).set('char', '•')
        for text, o in runs:
            r = p.add_run()
            r.text = text
            r.font.size = Pt(o.get('size', options.get('size', size)))
            r.font.bold = o.get('b', options.get('b', bold))
            r.font.italic = o.get('i', False)
            paint(r.font.color, o.get('color', options.get('color', color)))
            face = o.get('font', font)
            if face:
                r.font.name = '+mj-lt' if face == HEAD else face


def text(slide, x, y, w, h, paragraphs, size=14, color='ink', bold=False, align=None, anchor=MSO_ANCHOR.TOP, space=4, line=1.0, font=None, name=None):
    box = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    if name:
        box.name = name
    f = box.text_frame
    f.word_wrap = True
    f.vertical_anchor = anchor
    f.margin_left = f.margin_right = f.margin_top = f.margin_bottom = 0
    write(f, paragraphs, size, color, bold, align, space, line, font)
    return box


def flat(shape):
    """Remove the theme's effect reference so shapes render without shadows."""
    for ref in shape._element.iter(qn('a:effectRef')):
        ref.set('idx', '0')
    return shape


def card(slide, x, y, w, h, color='mist', radius=.06, line=None, name='Card'):
    s = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(x), Inches(y), Inches(w), Inches(h))
    s.adjustments[0] = min(.5, radius / min(w, h))
    fill(s, color)
    s.name = name
    flat(s)
    if line:
        paint(s.line.color, line)
        s.line.width = Pt(.75)
    else:
        s.line.fill.background()
    return s


def rect(slide, x, y, w, h, color, shape=MSO_SHAPE.RECTANGLE, name='Shape'):
    s = slide.shapes.add_shape(shape, Inches(x), Inches(y), Inches(w), Inches(h))
    fill(s, color)
    s.line.fill.background()
    flat(s)
    s.name = name
    return s


def line(slide, x1, y1, x2, y2, color='hair', width=1, dash=False):
    c = slide.shapes.add_connector(1, Inches(x1), Inches(y1), Inches(x2), Inches(y2))
    paint(c.line.color, color)
    c.line.width = Pt(width)
    flat(c)
    if dash:
        c.line.dash_style = MSO_LINE_DASH_STYLE.DASH
    return c


def panel(slide, x, y, w, h, heading, paragraphs, size=14, color='mist', head_color='deep', text_color='ink', head_size=16, space=5):
    card(slide, x, y, w, h, color)
    text(slide, x + .22, y + .17, w - .44, .34, heading, head_size, head_color, True)
    text(slide, x + .22, y + .6, w - .44, h - .72, paragraphs, size, text_color, space=space)


def stat(slide, x, y, w, number, label, color='deep', size=40, label_size=14, label_color='ink', gap=.75):
    text(slide, x, y, w, gap, number, size, color, True)
    text(slide, x, y + gap, w, 1.2, label, label_size, label_color)


def source(slide, value, color='market'):
    text(slide, .6, 7.04, 11.2, .25, 'Source: ' + value, 10, color, anchor=MSO_ANCHOR.MIDDLE, name='Source')


def bullets(items, **options):
    return [dict(runs=i, bullet=True, **options) for i in items]


def describe(shape, value):
    shape._element.xpath('.//p:cNvPr')[0].set('descr', value)


def grid49(slide, x, y, tile, names, lit, color='lr', gap=.05, size=9, dim='mist', dim_text='market', lit_text='white', description=None):
    group = slide.shapes.add_group_shape()
    group.name = '49-industry grid'
    for i, n in enumerate(names):
        s = group.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(x + (i % 7) * tile), Inches(y + (i // 7) * tile), Inches(tile - gap), Inches(tile - gap))
        on = n in lit
        fill(s, color if on else dim)
        s.line.fill.background()
        flat(s)
        s.name = n
        f = s.text_frame
        f.word_wrap = False
        f.margin_left = f.margin_right = f.margin_top = f.margin_bottom = 0
        f.vertical_anchor = MSO_ANCHOR.MIDDLE
        write(f, n, size, lit_text if on else dim_text, on, PP_ALIGN.CENTER, 0)
    if description:
        describe(group, description)
    return group


# ---------------------------------------------------------------- tables
def table(slide, x, y, widths, rows, row_h=.34, size=12, head_size=None, align=None, highlight=None, bold_rows=(), first_bold=True, wrap_h=None):
    shape = slide.shapes.add_table(len(rows), len(rows[0]), Inches(x), Inches(y), Inches(sum(widths)), Inches(row_h * len(rows)))
    shape.name = 'Table'
    t = shape.table
    pr = t._tbl.tblPr
    for key in ('bandRow', 'firstRow'):
        pr.set(key, '0')
    pr.set('firstRow', '1')
    pr.find(qn('a:tableStyleId')).text = '{2D5ABB26-0587-4C30-8999-92F81FD0307C}'
    for j, w in enumerate(widths):
        t.columns[j].width = Inches(w)
    for i, row in enumerate(rows):
        t.rows[i].height = Inches(wrap_h[i] if wrap_h else row_h)
        for j, value in enumerate(row):
            c = t.cell(i, j)
            c.margin_left = c.margin_right = Inches(.08)
            c.margin_top = c.margin_bottom = Inches(.02)
            c.vertical_anchor = MSO_ANCHOR.MIDDLE
            head = i == 0
            if head:
                c.fill.solid()
                paint(c.fill.fore_color, 'deep')
            elif highlight and i in highlight:
                c.fill.solid()
                paint(c.fill.fore_color, 'mist')
            else:
                c.fill.background()
            a = (align[j] if align else ('l' if j == 0 else 'r'))
            write(c.text_frame, [value if isinstance(value, list) else str(value)], (head_size or size) if head else size, 'white' if head else 'ink',
                  head or i in bold_rows or (j == 0 and first_bold), {'l': PP_ALIGN.LEFT, 'r': PP_ALIGN.RIGHT, 'c': PP_ALIGN.CENTER}[a], 0)
            c.text_frame.word_wrap = True
            if not head:
                tc = c._tc.get_or_add_tcPr()
                ln = etree.fromstring('<a:lnB xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main" w="6350"><a:solidFill><a:schemeClr val="accent6"/></a:solidFill></a:lnB>')
                tc.insert(0, ln)
    return shape


# ---------------------------------------------------------------- native charts
def _axis(axis, size=11, number=None, grid=False, visible=True, title=None, color='market'):
    axis.has_major_gridlines = grid
    if grid:
        paint(axis.major_gridlines.format.line.color, 'hair')
        axis.major_gridlines.format.line.width = Pt(.5)
    axis.major_tick_mark = XL_TICK_MARK.NONE
    axis.minor_tick_mark = XL_TICK_MARK.NONE
    axis.tick_labels.font.size = Pt(size)
    paint(axis.tick_labels.font.color, color)
    if number:
        axis.tick_labels.number_format = number
        axis.tick_labels.number_format_is_linked = False
    paint(axis.format.line.color, 'hair')
    if not visible:
        axis.visible = False
    if title:
        axis.has_title = True
        write(axis.axis_title.text_frame, title, size, 'market')


def _finish(frame, chart, legend, description, size=11, legend_pos=XL_LEGEND_POSITION.TOP):
    chart.has_title = False
    chart.font.size = Pt(size)
    chart.font.name = BODY
    chart.has_legend = legend
    if legend:
        chart.legend.position = legend_pos
        chart.legend.include_in_layout = False
        chart.legend.font.size = Pt(size + 1)
        paint(chart.legend.font.color, 'ink')
    describe(frame, description)


def layout_plot(chart, x, y, w, h):
    area = chart._chartSpace.chart.plotArea
    old = area.find(qn('c:layout'))
    if old is not None:
        area.remove(old)
    xml = ('<c:layout xmlns:c="http://schemas.openxmlformats.org/drawingml/2006/chart"><c:manualLayout><c:layoutTarget val="inner"/><c:xMode val="edge"/><c:yMode val="edge"/>'
           f'<c:x val="{x}"/><c:y val="{y}"/><c:w val="{w}"/><c:h val="{h}"/></c:manualLayout></c:layout>')
    area.insert(0, etree.fromstring(xml))


def bar_chart(slide, x, y, w, h, categories, series, colors, number='0.0', label_number=None, legend=None, horizontal=False, gap=60, overlap=-5,
              lo=None, hi=None, description='', size=11, label_size=11, labels=True, point_colors=None, stacked=False, value_axis=False, major=None):
    data = CategoryChartData()
    data.categories = categories
    for n, v in series:
        data.add_series(n, v)
    kind = {(False, False): XL_CHART_TYPE.COLUMN_CLUSTERED, (True, False): XL_CHART_TYPE.BAR_CLUSTERED,
            (False, True): XL_CHART_TYPE.COLUMN_STACKED, (True, True): XL_CHART_TYPE.BAR_STACKED}[(horizontal, stacked)]
    frame = slide.shapes.add_chart(kind, Inches(x), Inches(y), Inches(w), Inches(h), data)
    chart = frame.chart
    plot = chart.plots[0]
    plot.gap_width = gap
    plot.overlap = 100 if stacked else overlap
    plot.vary_by_categories = False
    for s, c in zip(plot.series, colors):
        s.format.fill.solid()
        paint(s.format.fill.fore_color, c)
        s.invert_if_negative = False
    if point_colors:
        for k, c in enumerate(point_colors):
            pt = plot.series[0].points[k]
            pt.format.fill.solid()
            paint(pt.format.fill.fore_color, c)
    if labels:
        plot.has_data_labels = True
        d = plot.data_labels
        d.number_format = label_number or number
        d.number_format_is_linked = False
        d.font.size = Pt(label_size)
        d.font.bold = True
        paint(d.font.color, 'ink')
        d.show_value = True
        if not stacked:
            d.position = XL_LABEL_POSITION.OUTSIDE_END
    _axis(chart.category_axis, size, color='ink')
    _axis(chart.value_axis, size, number, grid=value_axis, visible=value_axis)
    chart.category_axis.tick_label_position = XL_TICK_LABEL_POSITION.LOW
    if horizontal:
        chart.category_axis.reverse_order = True
    if lo is not None:
        chart.value_axis.minimum_scale = lo
    if hi is not None:
        chart.value_axis.maximum_scale = hi
    if major:
        chart.value_axis.major_unit = major
    _finish(frame, chart, len(series) > 1 if legend is None else legend, description, size)
    return chart


def signed_bars(slide, x, y, w, h, categories, values, up='lr', down='market', **k):
    """Two overlapping series keep negative bars negative and separately colored (data-point overrides do not)."""
    return bar_chart(slide, x, y, w, h, categories, [('Positive', [v if v >= 0 else None for v in values]), ('Negative', [v if v < 0 else None for v in values])],
                     [up, down], legend=False, overlap=100, **k)


def line_chart(slide, x, y, w, h, categories, series, colors, number='0', description='', size=11, end_labels=None, lo=None, hi=None, major=None,
               dates=False, right=.12, legend=False, value_title=None, width=2.25, year_step=2, cat_title=None, label_positions=None):
    data = CategoryChartData()
    data.categories = categories
    for n, v in series:
        data.add_series(n, v)
    frame = slide.shapes.add_chart(XL_CHART_TYPE.LINE, Inches(x), Inches(y), Inches(w), Inches(h), data)
    chart = frame.chart
    for k, (s, c) in enumerate(zip(chart.plots[0].series, colors)):
        s.smooth = False
        s.format.line.width = Pt(width)
        paint(s.format.line.color, c)
        s.marker.style = XL_MARKER_STYLE.NONE
        if end_labels and end_labels[k]:
            label = s.points[len(categories) - 1].data_label
            write(label.text_frame, end_labels[k], size, 'ink', True, space=0)
            label.position = label_positions[k] if label_positions else XL_LABEL_POSITION.RIGHT
    _axis(chart.category_axis, size, 'yyyy' if dates else None, color='ink', title=cat_title)
    _axis(chart.value_axis, size, number, grid=True, title=value_title)
    chart.category_axis.tick_label_position = XL_TICK_LABEL_POSITION.LOW
    if dates:
        ax = chart.category_axis._element
        for tag, val in [('c:baseTimeUnit', 'days'), ('c:majorUnit', str(year_step)), ('c:majorTimeUnit', 'years')]:
            old = ax.find(qn(tag))
            if old is not None:
                ax.remove(old)
            etree.SubElement(ax, qn(tag)).set('val', val)
    for v, attr in [(lo, 'minimum_scale'), (hi, 'maximum_scale'), (major, 'major_unit')]:
        if v is not None:
            setattr(chart.value_axis, attr, v)
    _finish(frame, chart, legend, description, size, XL_LEGEND_POSITION.BOTTOM)
    layout_plot(chart, .09 if value_title else .075, .03, 1 - .085 - right, .78 if (legend or cat_title) else .86)
    return chart


def xy_chart(slide, x, y, w, h, series, x_title, y_title, x_range, y_range, number='0', description='', size=11, legend=False, x_major=None, y_major=None):
    """series: dict(name, points, color, marker_size=None/int, line=None/width, dash, labels=[...], alpha)."""
    data = XyChartData()
    for s in series:
        d = data.add_series(s['name'])
        for px, py in s['points']:
            d.add_data_point(px, py)
    frame = slide.shapes.add_chart(XL_CHART_TYPE.XY_SCATTER, Inches(x), Inches(y), Inches(w), Inches(h), data)
    chart = frame.chart
    for spec, s in zip(series, chart.plots[0].series):
        if spec.get('line'):
            s.format.line.width = Pt(spec['line'])
            paint(s.format.line.color, spec['color'])
            if spec.get('dash'):
                s.format.line.dash_style = MSO_LINE_DASH_STYLE.DASH
        else:
            s.format.line.fill.background()
        m = spec.get('marker_size')
        if m:
            s.marker.style = XL_MARKER_STYLE.CIRCLE
            s.marker.size = m
            s.marker.format.fill.solid()
            paint(s.marker.format.fill.fore_color, spec['color'])
            if spec.get('alpha'):
                clr = s.marker.format.fill._xPr.find('.//' + qn('a:schemeClr'))
                etree.SubElement(clr, qn('a:alpha')).set('val', str(spec['alpha'] * 1000))
            s.marker.format.line.fill.background()
        else:
            s.marker.style = XL_MARKER_STYLE.NONE
        for k, value in enumerate(spec.get('labels', [])):
            if value:
                label = s.points[k].data_label
                write(label.text_frame, value, size, 'ink', True, space=0)
                label.position = spec.get('label_position', XL_LABEL_POSITION.RIGHT)
    _axis(chart.category_axis, size, number, grid=False, title=x_title)
    _axis(chart.value_axis, size, number, grid=True, title=y_title)
    chart.category_axis.minimum_scale, chart.category_axis.maximum_scale = x_range
    chart.value_axis.minimum_scale, chart.value_axis.maximum_scale = y_range
    if x_major:
        chart.category_axis.major_unit = x_major
    if y_major:
        chart.value_axis.major_unit = y_major
    _finish(frame, chart, legend, description, size)
    return chart


def forest(slide, x, y, w, rows, lo, hi, ticks, unit, label_w=2.7, row_h=.62, value_w=2.15, size=13):
    """Interval plot from editable shapes. rows: (label, estimate, low, high, color)."""
    px, pw = x + label_w, w - label_w - value_w
    pos = lambda v: px + (v - lo) / (hi - lo) * pw
    bottom = y + row_h * len(rows)
    for t in ticks:
        line(slide, pos(t), y, pos(t), bottom, 'market' if t == 0 else 'hair', 1.25 if t == 0 else .5, dash=t == 0)
        text(slide, pos(t) - .4, bottom + .05, .8, .22, f'{t:+g}'.replace('-', '−') if t else '0', 11, 'market', align=PP_ALIGN.CENTER)
    for i, (label, est, low, high, color) in enumerate(rows):
        cy = y + row_h * (i + .5)
        text(slide, x, cy - .25, label_w - .15, .5, label, size, 'ink', anchor=MSO_ANCHOR.MIDDLE)
        line(slide, pos(low), cy, pos(high), cy, color, 3)
        rect(slide, pos(est) - .08, cy - .08, .16, .16, color, MSO_SHAPE.OVAL, 'Estimate')
        text(slide, x + w - value_w + .15, cy - .25, value_w - .15, .5,
             [[(f'{est:+.2f} {unit}'.replace('-', '−'), {'b': True})], [(f'{low:+.2f} to {high:+.2f}'.replace('-', '−'), {'color': 'market', 'size': size - 1})]], size, anchor=MSO_ANCHOR.MIDDLE, space=0)
