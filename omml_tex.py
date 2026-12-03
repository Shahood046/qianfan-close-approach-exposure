"""Minimal LaTeX-subset to Office Math (OMML) converter for the display equations of the manuscript.

Supports sqrt, left/right (plain brackets), bar, Delta, phi, gamma, omega, approx, cos, sin, tfrac (linear a/b), min, rm text,
superscripts and subscripts, thin space and qquad spacing, letters, digits and the characters + - = ( ) [ ] , . *
(Backslashes are written as BS so that the file survives editors that treat the backslash specially.)
"""
import re
from xml.sax.saxutils import escape

BS = chr(92)
GREEK = {"Delta": "Δ", "phi": "φ", "gamma": "γ", "omega": "ω", "approx": "≈", "mu": "μ"}
FUNCS = {"cos", "sin", "min"}
TOKEN = re.compile(re.escape(BS) + "[A-Za-z]+|" + re.escape(BS) + "[,;]|[{}^_]|\\s+|.")


def run(text, plain=False):
    if not text:
        return ""
    sty = '<m:rPr><m:sty m:val="p"/></m:rPr>' if plain else ""
    return ('<m:r>' + sty + '<w:rPr><w:rFonts w:ascii="Cambria Math" w:hAnsi="Cambria Math"/></w:rPr>'
            '<m:t xml:space="preserve">' + escape(text) + '</m:t></m:r>')


class Parser:
    def __init__(self, s):
        self.t = TOKEN.findall(s)
        self.i = 0

    def peek(self):
        return self.t[self.i] if self.i < len(self.t) else None

    def next(self):
        x = self.t[self.i]
        self.i += 1
        return x

    def skip_space(self):
        while self.peek() is not None and self.peek().isspace():
            self.next()

    def group(self):
        self.skip_space()
        if self.peek() == "{":
            self.next()
            out = self.seq("}")
            self.next()
            return out
        return self.item_atom()

    def seq(self, end=None):
        out = ""
        while self.peek() is not None and self.peek() != end:
            out += self.item()
        return out

    def item(self):
        base = self.item_atom()
        sub = sup = None
        while self.peek() in ("^", "_"):
            op = self.next()
            arg = self.group()
            if op == "^":
                sup = arg
            else:
                sub = arg
        if sub and sup:
            return "<m:sSubSup><m:e>%s</m:e><m:sub>%s</m:sub><m:sup>%s</m:sup></m:sSubSup>" % (base, sub, sup)
        if sub:
            return "<m:sSub><m:e>%s</m:e><m:sub>%s</m:sub></m:sSub>" % (base, sub)
        if sup:
            return "<m:sSup><m:e>%s</m:e><m:sup>%s</m:sup></m:sSup>" % (base, sup)
        return base

    def item_atom(self):
        x = self.next()
        if x.isspace():
            return ""
        if x == "{":
            out = self.seq("}")
            self.next()
            return out
        if x in (BS + ",", BS + ";"):
            return run(" ")
        if x.startswith(BS):
            n = x[1:]
            if n == "qquad":
                return run("    ")
            if n in ("left", "right"):
                return self.item_atom()
            if n == "sqrt":
                return '<m:rad><m:radPr><m:degHide m:val="1"/></m:radPr><m:deg/><m:e>%s</m:e></m:rad>' % self.group()
            if n == "bar":
                return '<m:bar><m:barPr><m:pos m:val="top"/></m:barPr><m:e>%s</m:e></m:bar>' % self.group()
            if n == "tfrac":
                a = self.group()
                b = self.group()
                return '<m:f><m:fPr><m:type m:val="lin"/></m:fPr><m:num>%s</m:num><m:den>%s</m:den></m:f>' % (a, b)
            if n == "rm":
                txt = ""
                while self.peek() not in ("}", None):
                    txt += self.next()
                return run(txt.strip(), True)
            if n in FUNCS:
                if n == "min":
                    return run("min", True)
                self.skip_space()
                return "<m:func><m:fName>%s</m:fName><m:e>%s</m:e></m:func>" % (run(n, True), self.item())
            if n in GREEK:
                return run(GREEK[n])
            raise ValueError("unsupported command " + x)
        return run(x)


def to_omml(tex):
    tex = tex.strip().rstrip(",.").strip()
    return Parser(tex).seq()
