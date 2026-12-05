--[[
course-banner.lua: show the course name on every tutorial.

The course name comes from the `course` metadata field, which each chapter
folder sets once in its _metadata.yml, for example

    course: "Introduction to Machine Learning"

  * html: a blue banner at the top of the page (styled by .course-banner in
          assets/custom.scss).
  * pdf:  defines \coursename, which assets/preamble.tex puts in the
          left-hand page header.
]]

local DEFAULT_COURSE = "Machine Learning"
local SCHOOL = "James Watt School of Engineering, University of Glasgow"

local function escape_html(s)
  return (s:gsub("&", "&amp;"):gsub("<", "&lt;"):gsub(">", "&gt;"))
end

local function escape_latex(s)
  return (s:gsub("([&%%#_{}$])", "\\%1"))
end

function Meta(meta)
  local course = DEFAULT_COURSE
  if meta.course then
    course = pandoc.utils.stringify(meta.course)
  end

  if quarto.doc.is_format("html") then
    quarto.doc.include_text("before-body",
      '<div class="course-banner">\n  <strong>' .. escape_html(course) ..
      '</strong> &middot;\n  ' .. SCHOOL .. '\n</div>')
  elseif quarto.doc.is_format("latex") then
    quarto.doc.include_text("in-header",
      "\\def\\coursename{" .. escape_latex(course) .. "}")
  end
  return nil
end
