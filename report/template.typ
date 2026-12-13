// Page layout and helpers for the report. Content lives in report.typ.

#let data = json("/report/generated/data.json")

#let accent = rgb("#1f4e79")
#let sans = ("Apple SD Gothic Neo", "NanumGothic")
#let serif = ("NanumMyeongjo",)

#let setup(title: "", author: "", byline: [], body) = {
  set document(title: title, author: author)
  set page(paper: "a4", margin: (x: 1.8cm, y: 1.8cm), numbering: "1 / 1",
           number-align: center)
  set text(font: serif, size: 9.5pt, lang: "ko")
  set par(justify: true, leading: 0.62em, spacing: 0.9em)
  set heading(numbering: "1.1")
  show heading: set text(font: sans, fill: accent)
  show heading.where(level: 1): it => { v(0.6em); set text(size: 12.5pt); it; v(0.2em) }
  show heading.where(level: 2): set text(size: 10.5pt)
  show heading.where(level: 3): set text(size: 9.5pt)
  show raw: set text(font: ("Menlo", "NanumGothic"), size: 8.5pt)
  show figure.caption: set text(size: 8.5pt)
  show figure: set block(breakable: false)
  set table(stroke: (x, y) => (top: if y <= 1 { 0.6pt } else { 0pt }, bottom: 0.6pt + luma(200)),
            inset: (x: 5pt, y: 3.5pt))
  show table: set text(size: 8.5pt)
  show table: set par(justify: false)
  set math.equation(numbering: none)

  align(center)[
    #text(font: sans, size: 16pt, weight: "bold", fill: accent)[#title] \
    #v(0.2em)
    #text(font: sans, size: 9.5pt)[#byline]
  ]
  v(0.4em)
  body
  // total page count, read by report/build.py
  context [#metadata(counter(page).final().first()) <total-pages>]
}

// ── boxes ──

// Something still to write. build.py counts these; none may remain at submission.
#let todo(body) = [#box(fill: rgb("#fde8e8"), stroke: 0.5pt + rgb("#d33"), inset: 4pt, radius: 2pt,
  width: 100%)[#text(font: sans, size: 8.5pt, fill: rgb("#a00"))[*TODO* #body]]#metadata(none) <todo>]

// The prediction of an experiment, written before running it.
#let prediction(date: none, body) = block(fill: rgb("#eef4fb"), stroke: (left: 2pt + accent),
  inset: (x: 7pt, y: 5pt), width: 100%)[
  #text(font: sans, size: 8.5pt, fill: accent)[*예측* #if date != none [(실행 전 작성: #date)]] \
  #body
]

#let placeholder(msg, height: 3cm) = rect(width: 100%, height: height, fill: luma(245),
  stroke: (dash: "dashed", paint: luma(160)))[#align(center + horizon)[
  #text(font: sans, size: 8pt, fill: luma(110))[#msg]]]

// ── numbers and figures from data.json ──

#let fmt(v, digits: 2) = {
  if v == none { "–" }
  else if type(v) == float {
    // fixed number of decimals: 0.7 -> "0.70"
    let s = str(calc.round(v, digits: digits))
    if digits == 0 { s } else {
      let parts = s.split(".")
      let dec = if parts.len() > 1 { parts.at(1) } else { "" }
      parts.at(0) + "." + dec + "0" * (digits - dec.len())
    }
  }
  else { str(v) }
}

#let stats(exp) = data.experiments.at(exp).stats

// Table from results/<exp>/stats.json, key "table" (or `key`): {"columns": [...], "rows": [[...]]}.
#let exp-table(exp, caption, key: "table", digits: 2, align-first: left, size: 8.5pt) = {
  let s = stats(exp)
  if s == none or key not in s {
    figure(placeholder([#exp 결과 없음: #raw("python run.py --exp " + exp) 실행 후 `report/build.py`], height: 1.6cm),
           caption: caption, kind: table)
  } else {
    let t = s.at(key)
    figure(caption: caption, kind: table, text(size: size, table(
      columns: t.columns.len(),
      align: (col, _) => if col == 0 { align-first } else { right },
      table.header(..t.columns.map(c => text(font: sans)[*#c*])),
      ..t.rows.flatten().map(v => [#fmt(v, digits: digits)]),
    )))
  }
}

// Figure results/<exp>/<name>; a dashed box until the file exists.
#let exp-figure(exp, name, caption, width: 100%) = {
  let path = "/results/" + exp + "/" + name
  if path in data.experiments.at(exp).figures {
    figure(image(path, width: width), caption: caption)
  } else {
    figure(placeholder([#path 없음]), caption: caption)
  }
}

#let panorama-figure(set-name, caption) = {
  let p = data.panorama.at(set-name).image
  if p == none { figure(placeholder("results/panorama/" + set-name + ".jpg 없음"), caption: caption) }
  else { figure(image(p, width: 100%), caption: caption) }
}

// Markdown text from build.py: [{"code": bool, "text": str}, ...]
#let md(segs) = segs.map(s => if s.code { raw(s.text) } else { s.text }).join()
