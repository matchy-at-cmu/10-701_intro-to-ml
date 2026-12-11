
#let cheatsheet(
  title: [Paper Title],

  // An array of authors. For each author you can specify a name,
  // department, organization, location, and email. Everything but
  // but the name is optional.
  authors: (),

  // The article's paper size. Also affects the margins.
  paper-size: "us-letter",

  // The content.
  body
) = {
  let line_skip = 0.22em
  let font_size = 5.22pt
  let level1_color = "#c3a2d9";
  let level2_color = "#d2b7e2";
  let level3_color = "#dfc9eb";
  let level4_color = "#e9d9f2";
  let level5_color = "#f2e9f8";

  set block(spacing: line_skip)
  set par(leading: line_skip, spacing: line_skip, justify: false)
  set list(spacing: line_skip, tight: true, indent: 0.25em, body-indent: 0.25em)
  set enum(spacing: line_skip, tight: true, indent: 0.25em, body-indent: 0.25em)
  show math.equation.where(block: true): set block(above: 0.19em, below: 0.19em)

  // Configure the page (no header for max content space).
  set page(
    paper: paper-size,
    flipped: true,
    margin: 3.0mm,
  )

set text(
  size: font_size,
  font: ("Libertinus Serif", "Sarasa UI SC"),
  lang: "zh",
  region: "cn",
)

set table(
  inset: (x: 1pt, y: 0.8pt),
  stroke: 0.4pt + gray
)

  set terms(hanging-indent: 0mm)

  show outline.entry.where(level: 1): set text(weight: "bold")

  show heading: set text(black, size: font_size)
  show heading: set block(
    radius: 0.5mm,
    inset: 0.45mm,
    width: 100%,
    above: line_skip,
    below: line_skip,
  )
  show heading.where(level: 1): set block(fill: rgb(level1_color))
  show heading.where(level: 2): set block(fill: rgb(level2_color))
  show heading.where(level: 3): set block(fill: rgb(level3_color))
  show heading.where(level: 4): set block(fill: rgb(level4_color))
  show heading.where(level: 5): set block(fill: rgb(level5_color))
  set heading(numbering: "1.1")

  columns(4, gutter: 0.55mm, body)
}
