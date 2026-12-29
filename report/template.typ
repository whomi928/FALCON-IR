// ============================================================================
//  Inter IIT Tech Meet 15.0 — mid-term paper template
// ----------------------------------------------------------------------------
//  One design for every problem statement: a technical-report cover page, an
//  abstract, numbered sections, a two-column body and a running header/footer.
//
//  Anonymity rule: never print your institute's name or logo. Use the team
//  code only.
//
//  Formatting rule: Helvetica or Garamond (or LaTeX), minimum 10 pt, 1.15
//  line spacing. Default here: New Computer Modern 10 pt, leading 0.44em.
// ============================================================================

#import "@preview/codly:2.0.0" as codly

#let theme = rgb("#B30A0A")
#let ink = rgb("#111111")
#let muted = luma(95)
#let rule = luma(205)

#let font-stacks = (
  helvetica: ("Helvetica", "Helvetica Neue", "Arial"),
  garamond: ("EB Garamond", "Libertinus Serif"),
  computer-modern: ("New Computer Modern",),
)

// A4/letter margins from the official charged-ieee template.
#let ieee-margins(paper-size) = if paper-size == "a4" {
  (x: 41.5pt, top: 80.51pt, bottom: 89.51pt)
} else {
  (
    x: (50pt / 216mm) * 100%,
    top: (55pt / 279mm) * 100%,
    bottom: (64pt / 279mm) * 100%,
  )
}

// ---------------------------------------------------------------------------
//  Small pieces
// ---------------------------------------------------------------------------

#let as-logo(logo, height) = if logo == none {
  none
} else if type(logo) == str {
  image(logo, height: height)
} else {
  logo
}

// Section-like heading without a number (Contents, References).
#let plain-heading(title) = block(above: 1.4em, below: 0.6em)[
  #set par(first-line-indent: 0em)
  #align(center)[
    #set text(size: 10pt, weight: "regular")
    #smallcaps[#title]
  ]
]

// A quiet note box, for the occasional aside.
#let panel(title: none, body) = block(
  width: 100%,
  inset: (x: 10pt, y: 8pt),
  fill: luma(247),
  stroke: (left: 2pt + ink),
  above: 0.9em,
  below: 0.9em,
)[
  #set par(first-line-indent: 0em)
  #if title != none {
    text(size: 10pt, weight: "bold")[#title]
    v(0.2em)
  }
  #body
]

#let callout = panel

// Booktabs-style table: top/mid/bottom rules, no vertical rules, no row fill.
// Pass `table.header(...)` in the cells and the mid rule is inserted after it.
#let booktabs(columns: auto, align: auto, ..cells) = {
  set text(size: 8pt, hyphenate: false)
  set par(justify: false)
  let body = ()
  for cell in cells.pos() {
    if cell.func() == table.hline { continue }
    body.push(cell)
    if cell.func() == table.header {
      body.push(table.hline(stroke: 0.5pt + ink))
    }
  }
  table(
    columns: columns,
    align: align,
    stroke: none,
    inset: (x: 4pt, y: 3pt),
    fill: none,
    table.hline(stroke: 0.8pt + ink),
    ..body,
    table.hline(stroke: 0.8pt + ink),
  )
}

// Float helpers shared by all reports.
//
// `scope: "parent"` lets a float escape a `#twocol[...]` block and span the
// full text width. Without it, the float stays inside the current column.
// Every helper floats to the top of the page or column (`placement: top`).

// Full-width arbitrary content, e.g. a wide table or a group of figures.
#let wide(body) = place(top, scope: "parent", float: true, clearance: 1em, body)

// Full-width figure: spans both columns when used inside `#twocol`.
#let wfig(body, caption, ..args) = figure(body, caption: caption, placement: top, scope: "parent", ..args)

// Single-column figure. Pass `placement: none` for an inline visual that
// should stay exactly where it appears instead of floating to the top.
#let cfig(body, caption, placement: top, ..args) = figure(body, caption: caption, placement: placement, ..args)

// Full-width table: spans both columns when used inside `#twocol`.
#let wtab(t, caption, ..args) = figure(t, caption: caption, placement: top, scope: "parent", ..args)

// Single-column table. Pass `placement: none` for an inline table.
#let ctab(t, caption, placement: top, ..args) = figure(t, caption: caption, placement: placement, ..args)

// Build a table from two arrays instead of writing every cell by hand.
//   #data-table(( "Round", "PnL" ), (("1", "8.48"), ("2", "45.30")))
//   #let rows = csv("data.csv", row-type: array)
//   #data-table(rows.first(), rows.slice(1))
#let data-table(headers, rows, columns: auto, align: left) = booktabs(
  columns: if columns == auto { headers.len() } else { columns },
  align: align,
  table.header(..headers.map(h => [*#h*])),
  ..rows.flatten().map(c => [#c]),
)

// Two-column body with the same gutter as the IEEE template.
#let twocol(body) = columns(2, body)

// Kept for backward compatibility: a centred abstract block (the cover now
// renders the abstract itself, so you normally pass `abstract:` instead).
#let paper-abstract(body) = align(center)[
  #block(width: 88%)[
    #set par(justify: false, first-line-indent: 0em)
    #text(size: 10pt, weight: "bold")[Abstract]
    #v(0.3em)
    #body
  ]
]

// Tracks the contents page so the shared footer can label it "Contents"
// instead of repeating the body's page number.
#let on-toc-page = state("interiit-on-toc-page", false)

// A standalone contents page. Call it wherever you want it in the body.
#let toc(title: [Contents], depth: 2) = {
  on-toc-page.update(true)
  page(
    columns: 1,
    numbering: none,
  )[
    #plain-heading(title)
    #outline(title: none, depth: depth)
  ]
  on-toc-page.update(false)
  counter(page).update(1)
}

// Tracks whether we are still in the main content. Only the page-limit
// highlight uses it; the footer layout never changes.
#let in-main = state("interiit-in-main", true)

#let end-main-content() = {
  pagebreak(weak: true)
  in-main.update(false)
}

// Small letter-spaced label used on the cover (field names, section tags).
#let cover-label(t) = text(size: 8pt, fill: muted, tracking: 0.08em)[#smallcaps[#t]]

// ---------------------------------------------------------------------------
//  The paper
// ---------------------------------------------------------------------------

#let interiit-report(
  ps-title: [Problem Statement Title],
  ps-short-title: none,
  subtitle: none,
  ps-provider: [Problem Statement Provider],
  team-code: "0000",
  report-kind: "Mid-Term Report",
  date: none,
  page-limit: none,
  front-matter-pages: 0,
  cover: true,
  cover-footer: none,
  font-family: "computer-modern",
  font: none,
  font-size: 10pt,
  leading: 0.44em,
  paper-size: "a4",
  column-gutter: 12pt,
  figure-supplement: [Fig.],
  table-numbering: "I",
  show-page-limit: true,
  abstract: none,
  keywords: (),
  event-logo: none,
  event-name: [INTER IIT #linebreak() #text(weight: "bold")[TECH MEET 15.0]],
  ps-logo: none,
  body,
) = {
  let ps-short-title = if ps-short-title == none { ps-title } else { ps-short-title }
  let date = if date == none {
    datetime.today().display("[day] [month repr:long] [year]")
  } else {
    date
  }
  let font = if font != none {
    font
  } else {
    font-stacks.at(font-family, default: font-family)
  }

  set document(title: ps-title, author: "Team " + team-code)

  set text(
    font: font,
    size: font-size,
    lang: "en",
    region: "in",
    hyphenate: true,
    // IEEEtran widens interword spacing slightly.
    spacing: 0.35em,
  )
  set par(
    justify: true,
    leading: leading,
    spacing: 0.5em,
    first-line-indent: 1em,
  )
  set columns(gutter: column-gutter)

  // IEEE-style numbering: I., A., a).
  set heading(numbering: (..nums) => {
    let n = nums.pos()
    if n.len() == 1 {
      numbering("I.", n.at(0))
    } else if n.len() == 2 {
      numbering("A.", n.at(1))
    } else {
      numbering("a)", n.at(2))
    }
  })
  set math.equation(numbering: "(1)")
  show math.equation: set block(spacing: 0.65em)

  // Scale any block equation that is wider than the current text measure, so
  // it cannot collide with its number or the column edge.
  show math.equation: it => {
    if not it.block {
      return it
    }
    layout(size => {
      let natural = measure(it)
      if natural.width > size.width {
        let factor = size.width / natural.width
        scale(
          x: factor * 100%,
          y: factor * 100%,
          origin: center,
          reflow: true,
          it,
        )
      } else {
        it
      }
    })
  }

  // Tables & figures, following the IEEE template: 15.5pt clearances, 8pt
  // captions, "TABLE I" for tables and "Fig. 1" for images. Table captions
  // sit above and are centred; figure captions sit below and are left-aligned.
  show figure: set block(spacing: 15.5pt)
  show figure: set block(breakable: false)
  // Long tables must be allowed to split across pages; images stay intact.
  show figure.where(kind: table): set block(breakable: true)
  show figure: set place(clearance: 15.5pt)
  set figure(gap: 0.55em)
  show figure.where(kind: table): set figure.caption(position: top, separator: [\ ])
  show figure.where(kind: table): set text(size: 8pt)
  show figure.where(kind: table): set figure(numbering: table-numbering)
  show figure.where(kind: image): set figure(supplement: figure-supplement, numbering: "1")
  show figure.caption: set text(size: 8pt)
  show figure.caption: set align(start)
  show figure.caption.where(kind: table): set align(center)
  set figure.caption(separator: [. ])

  // charged-ieee leaves list spacing at `auto`, so items inherit its 0.5em
  // paragraph spacing. We now use the same paragraph spacing; pinning 0.5em
  // here keeps the item gap explicit.
  set list(indent: 10pt, body-indent: 9pt, spacing: 0.5em)
  set enum(numbering: "1)a)i)", indent: 10pt, body-indent: 9pt, spacing: 0.5em)

  show table: set text(size: 8pt)
  set table(
    stroke: (x, y) => if y == 0 {
      (top: 1pt + ink, bottom: 0.5pt + ink)
    } else {
      (bottom: 0.25pt + luma(225))
    },
    inset: (x: 5pt, y: 4pt),
    fill: (x, y) => if y == 0 { luma(242) },
  )

  // ---- code ---------------------------------------------------------------
  show raw: set text(
    font: ("TeX Gyre Cursor", "DejaVu Sans Mono"),
    ligatures: false,
    size: 1em / 0.8,
    spacing: 100%,
  )
  // Code blocks: line numbers and language badges via codly.
  show: codly.theme("clean")
  show: codly.set_(radius: 2pt, padding: (x: 8pt, y: 6pt), )
  show: codly.line-set_(fill: luma(248))
  show raw.where(block: true): codly.new
  // Inline code keeps the raw font and its light background.
  show raw.where(block: false): it => box(
    fill: luma(243),
    inset: (x: 2pt, y: 0pt),
    it,
  )

  // ---- headings -----------------------------------------------------------
  // Follow charged-ieee: centered small-caps Roman level 1, italic lettered
  // level 2, and "a)" level 3. The cover and running header/footer are
  // untouched.
  show heading: it => {
    let levels = counter(heading).get()
    let deepest = if levels != () { levels.last() } else { 1 }

    set text(10pt, weight: 400)
    if it.level == 1 {
      // Acknowledgment-style headings stay unnumbered.
      let is-ack = it.body in (
        [Acknowledgment],
        [Acknowledgement],
        [Acknowledgments],
        [Acknowledgements],
      )
      set align(center)
      set text(if is-ack { 10pt } else { 11pt })
      show: block.with(above: 15pt, below: 13.75pt, sticky: true)
      show: smallcaps
      if it.numbering != none and not is-ack {
        numbering("I.", deepest)
        h(7pt, weak: true)
      }
      it.body
    } else if it.level == 2 {
      // Bold rather than italic, following the ML/CS conference convention
      // (CVPR, ICML, AAAI, NeurIPS, AMS). Level 3 stays italic for hierarchy.
      set text(weight: "bold")
      // Same spacing as charged-ieee for level-2 subheadings.
      show: block.with(spacing: 10pt, sticky: true)
      if it.numbering != none {
        numbering("A.", deepest)
        h(7pt, weak: true)
      }
      it.body
    } else [
      #if it.level == 3 {
        numbering("a)", deepest)
        [ ]
      }
      _#(it.body):_
    ]
  }

  // ---- captions & links ---------------------------------------------------
  // Caption supplements follow IEEE: TABLE I in small caps, Fig. 1 otherwise.
  // Wrapping the caption in a block keeps it from starting a paragraph, so
  // `par.first-line-indent` never applies to captions.
  show figure: fig => {
    let prefix = if fig.kind == table {
      [TABLE]
    } else if fig.kind == image {
      [Fig.]
    } else {
      [#fig.supplement]
    }
    let numbers = numbering(fig.numbering, ..fig.counter.at(fig.location()))
    show figure.caption: it => block(width: 100%)[
      #prefix~#numbers#it.separator#it.body
    ]
    show figure.caption.where(kind: table): smallcaps
    fig
  }

  // Equation references print "(1)", as in IEEEtran, not "Equation 1".
  show ref: it => {
    if it.element != none and it.element.func() == math.equation {
      link(
        it.element.location(),
        numbering(it.element.numbering, ..counter(math.equation).at(it.element.location())),
      )
    } else {
      it
    }
  }

  show link: set text(fill: theme)

  // Bibliography entries follow the IEEE size and block spacing.
  show std.bibliography: set text(8pt)
  show std.bibliography: set block(spacing: 0.5em)
  set std.bibliography(title: text(10pt)[References], style: "ieee")

  // ---- page furniture -----------------------------------------------------
  // Cover masthead, reused when there is no separate title page.
  let cover-header = [
    #set par(justify: false, first-line-indent: 0em)
    #set text(hyphenate: false)

    // 1. Masthead
    #grid(
      columns: (1fr, auto),
      column-gutter: 1em,
      align: (left + horizon, right + horizon),
      grid(
        columns: (auto, auto, auto, auto),
        column-gutter: 10pt,
        align: left + horizon,
        if event-logo != none { as-logo(event-logo, 0.95cm) },
        if event-name != none { text(size: 14pt)[#event-name] },
        rect(width: 0.6pt, height: 1cm, fill: luma(170)),
        if ps-logo != none {
          as-logo(ps-logo, 0.9cm)
        } else {
          text(size: 10pt, style: "italic", fill: muted)[#ps-provider]
        },
      ),
      [
        #cover-label[Team] #linebreak()
        #text(size: 17pt, weight: "bold", fill: theme, tracking: 0.06em)[#team-code]
      ],
    )

    // 2. Double rule
    #v(8pt)
    #line(length: 100%, stroke: 1.6pt + theme)
  ]


  let body-header = context {
    // With no title page, the cover masthead is the first-page header.
    if not cover and counter(page).get().first() == 1 {
      cover-header
      return
    }
    set text(size: 8pt, fill: muted, style: "italic")
    grid(
      columns: (1fr, auto),
      column-gutter: 1em,
      align: (left, right),
      ps-short-title,
      [Team #team-code],
    )
    v(1pt)
    line(length: 100%, stroke: 0.4pt + rule)
  }

  let body-footer = context {
    set text(size: 8pt, fill: muted, style: "italic")
    let p = counter(page).get().first() + front-matter-pages
    let total = counter(page).final().first() + front-matter-pages
    let over = show-page-limit and page-limit != none and in-main.get() and p > page-limit
    let on-toc = on-toc-page.get()
    line(length: 100%, stroke: 0.4pt + rule)
    v(1pt)
    grid(
      columns: (1fr, auto),
      column-gutter: 1em,
      align: (left, right),
      report-kind,
      if on-toc {
        [Contents]
      } else {
        text(
          fill: if over { theme } else { muted },
          weight: if over { "bold" } else { "regular" },
        )[Page #p of #total]
      },
    )
  }

  // ---- title page ---------------------------------------------------------
  //  Layout, top to bottom:
  //    1. masthead      event identity (left) · problem-statement provider (right)
  //    2. double rule   heavy accent + hairline, like a journal masthead
  //    3. title block   report-type overline, title, optional subtitle
  //    4. record strip  Provider · Date · Page limit
  //    5. abstract      set off by an accent bar, with keywords
  //    6. colophon      anonymity note, one hairline above
  if cover {
    // Record strip: label row above value row, framed by hairlines.
    let record = (
      ("Provider", ps-provider),
      ("Date", [#date]),
    )
    if page-limit != none {
      record.push(("Page limit", [#page-limit pages]))
    }

    page(
      paper: paper-size,
      margin: ieee-margins(paper-size),
      header: none,
      footer: none,
      numbering: none,
    )[
      #set par(justify: false, first-line-indent: 0em)
      #set text(hyphenate: false)

      // 1. Masthead and double rule
      #cover-header

      #v(1fr)

      // 3. Title block
      #text(size: 8pt, weight: "bold", fill: theme, tracking: 0.2em)[#upper(report-kind)]
      #v(0.7em)
      #block(width: 94%)[
        #set par(leading: 0.28em)
        #set text(hyphenate: false)
        #text(size: 27pt, weight: "bold", fill: ink)[#ps-title]
      ]
      #if subtitle != none [
        #v(0.6em)
        #block(width: 85%)[
          #set par(leading: 0.4em)
          #set text(hyphenate: false)
          #text(size: 13pt, fill: muted)[#subtitle]
        ]
      ]

      // 5. Abstract and keywords
      #if abstract != none [
        #v(1.8em)
        #block(
          width: 100%,
          inset: (left: 12pt, y: 1pt),
          stroke: (left: 1.6pt + theme),
        )[
          #cover-label[Abstract]
          #set par(justify: true, leading: leading, first-line-indent: 0em)
          #abstract
          #if keywords.len() > 0 [
            #v(0.7em)
            #cover-label[Keywords] #h(0.6em) #keywords.join([ #h(0.3em)·#h(0.3em) ])
          ]
        ]
      ] else if keywords.len() > 0 [
        #v(1.8em)
        #cover-label[Keywords] #h(0.6em) #keywords.join([ #h(0.3em)·#h(0.3em) ])
      ]

      #v(1.6fr)

      // 6. Colophon
      #line(length: 100%, stroke: 0.4pt + rule)
      #v(1pt)
      #grid(
        columns: (1fr, auto),
        column-gutter: 1em,
        align: (left, right),
        text(size: 10pt, fill: muted, style: "italic")[#report-kind],
        if cover-footer != none {
          text(size: 10pt, fill: muted, style: "italic")[#cover-footer]
        } else {
          text(size: 10pt, fill: muted, style: "italic")[Team #team-code]
        },
      )
    ]
  }

  // ---- body ---------------------------------------------------------------
  set page(
    numbering: "1",
    paper: paper-size,
    margin: ieee-margins(paper-size),
    header: body-header,
    footer: body-footer,
    header-ascent: 15%,
    footer-descent: 15%,
  )
  counter(page).update(1)

  body
}

// ---------------------------------------------------------------------------
//  Back matter helpers
// ---------------------------------------------------------------------------

#let references(path, style: "ieee") = {
  plain-heading([References])
  set text(size: 8pt)
  set par(first-line-indent: 0em, justify: false, leading: 0.4em)
  bibliography(path, style: style, title: none)
}

#let appendix(title: [Appendix], body) = {
  pagebreak(weak: true)
  plain-heading(title)
  body
}
