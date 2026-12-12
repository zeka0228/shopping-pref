"""Read a product page from a URL or a PDF into the demo's input fields (user request 2026-12-12 23:04 KST).

    url  -> fetch HTML -> visible text + JSON-LD Product + spec tables + image count
    pdf  -> text layer (pypdf if installed; otherwise the PDF goes to the model as a document)
Then one model call picks out: product name, the description AS WRITTEN (verbatim sentences only), and the structured
facts the source states (spec table, JSON-LD, bullet specs). Every description sentence must be found in the source
text, otherwise it is dropped (no paraphrase, no invented facts). Images are counted, not read: image facts are later
work (rule R15). Fetched pages and PDFs stay on this PC (demo/storage); nothing is committed.
"""
from __future__ import annotations

import base64
import io
import json
import os
import re
from html.parser import HTMLParser

MAX_CHARS = 30_000
UA = ("Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) "
      "Chrome/140.0 Safari/537.36")


class _Page(HTMLParser):
    SKIP = {"script", "style", "noscript", "svg", "nav", "footer", "header", "form", "button", "select", "iframe"}
    BLOCK = {"p", "div", "li", "br", "tr", "h1", "h2", "h3", "h4", "h5", "h6", "section", "article", "td", "th", "dt", "dd", "table"}

    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.parts, self.skip, self.title, self._in_title = [], 0, "", False
        self.jsonld, self._in_ld, self._ld = [], False, []
        self.meta, self.images = {}, []

    def handle_starttag(self, tag, attrs):
        a = dict(attrs)
        if tag == "script" and (a.get("type") or "").lower() == "application/ld+json":
            self._in_ld, self._ld = True, []
            return
        if tag in self.SKIP:
            self.skip += 1
        if tag == "title":
            self._in_title = True
        if tag == "meta" and a.get("content"):
            k = (a.get("property") or a.get("name") or "").lower()
            if k in ("og:title", "og:description", "description", "product:brand", "og:site_name"):
                self.meta[k] = a["content"].strip()
        if tag == "img":
            self.images.append({"src": a.get("src") or a.get("data-src") or "", "alt": (a.get("alt") or "").strip()})
        if tag in self.BLOCK:
            self.parts.append("\n")

    def handle_endtag(self, tag):
        if tag == "script" and self._in_ld:
            self._in_ld = False
            try:
                self.jsonld.append(json.loads("".join(self._ld)))
            except ValueError:
                pass
            return
        if tag in self.SKIP and self.skip:
            self.skip -= 1
        if tag == "title":
            self._in_title = False
        if tag in self.BLOCK:
            self.parts.append("\n")

    def handle_data(self, data):
        if self._in_ld:
            self._ld.append(data)
        elif self._in_title:
            self.title += data
        elif not self.skip:
            self.parts.append(data)

    def text(self) -> str:
        t = re.sub(r"[ \t\r\f\v]+", " ", "".join(self.parts))
        return re.sub(r"\n\s*\n+", "\n", t).strip()


def _products(ld) -> list[dict]:
    out = []
    if isinstance(ld, list):
        for x in ld:
            out += _products(x)
    elif isinstance(ld, dict):
        t = ld.get("@type")
        if t == "Product" or (isinstance(t, list) and "Product" in t):
            out.append({k: v for k, v in ld.items() if k not in ("@context", "image", "offers", "review", "aggregateRating")})
        for k in ("@graph", "mainEntity", "itemListElement"):
            if k in ld:
                out += _products(ld[k])
    return out


def from_url(url: str) -> dict:
    import httpx
    if not re.match(r"^https?://", url):
        raise ValueError("http(s) 주소만 읽을 수 있습니다")
    r = httpx.get(url, headers={"User-Agent": UA, "Accept-Language": "en-US,en;q=0.8,ko;q=0.6"}, timeout=20,
                  follow_redirects=True)
    r.raise_for_status()
    if "application/pdf" in r.headers.get("content-type", "").lower() or r.content[:5] == b"%PDF-":
        src = from_pdf(r.content, str(r.url).rsplit("/", 1)[-1] or "linked.pdf")  # a link to a PDF: read it as a PDF
        src["source"] = str(r.url)
        return src
    p = _Page()
    p.feed(r.text)
    text = p.text()
    return {"kind": "url", "source": str(r.url), "title": p.title.strip(), "meta": p.meta, "jsonld_product": _products(p.jsonld),
            "text": text[:MAX_CHARS], "text_chars": len(text), "truncated": len(text) > MAX_CHARS,
            "images": {"count": len(p.images), "with_alt": sum(bool(i["alt"]) for i in p.images)}}


def from_pdf(data: bytes, name: str = "upload.pdf") -> dict:
    text, pages, imgs = "", None, None
    try:
        from pypdf import PdfReader
        rd = PdfReader(io.BytesIO(data))
        pages = len(rd.pages)
        text = "\n".join((pg.extract_text() or "") for pg in rd.pages)
        try:
            imgs = sum(len(pg.images) for pg in rd.pages)
        except Exception:  # noqa: BLE001  image listing is best effort
            imgs = None
    except ImportError:
        pass
    text = re.sub(r"[ \t]+", " ", text).strip()
    return {"kind": "pdf", "source": name, "title": "", "meta": {}, "jsonld_product": [], "text": text[:MAX_CHARS],
            "text_chars": len(text), "truncated": len(text) > MAX_CHARS, "pages": pages,
            "images": {"count": imgs, "with_alt": None}, "_pdf": data if len(text) < 200 else None}


SCHEMA = {"type": "object", "properties": {
    "product_name": {"type": "string"},
    "description_sentences": {"type": "array", "items": {"type": "string"}},
    "facts": {"type": "array", "items": {"type": "object", "properties": {
        "field": {"type": "string"}, "value": {"type": "string"}, "from": {"type": "string"}},
        "required": ["field", "value", "from"], "additionalProperties": False}},
    "not_a_product_page": {"type": "boolean"}},
    "required": ["product_name", "description_sentences", "facts", "not_a_product_page"], "additionalProperties": False}
SYSTEM = ("You get the raw text of one product page (from a web page or a PDF), plus any structured product data. "
          "Return (1) product_name; (2) description_sentences: the product description AS WRITTEN on the page, copied "
          "verbatim sentence by sentence, in order. Copy only text about this product (no navigation, reviews, other "
          "products, shipping banners, cookie notices). Never paraphrase, translate, merge or fix sentences. (3) facts: "
          "every product fact the source states in a structured way (spec table, bullet list of specs, JSON-LD fields such "
          "as material, color, weight, size, care, origin, features), one per item, value copied as written; from = "
          "'spec table', 'bullets', 'json-ld' or 'description'. Do not add facts the source does not state. "
          "(4) not_a_product_page = true if this is not a single product's page.")


ID_FIELDS = {"sku", "mpn", "productid", "product_id", "@id", "url", "id", "item_number", "model_number", "upc", "ean", "isbn", "commodity_code", "hs_code", "tariff_code", "barcode"}


def _norm(s: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[“”\"'‘’]", "", s)).strip().lower()


def structure(src: dict, mock: bool = False) -> dict:
    """Model call -> name, verbatim description, fact sheet. Drops description sentences not found in the source text."""
    if mock:
        sents = [s.strip() for s in re.split(r"(?<=[.!?])\s+", src["text"]) if len(s.split()) >= 4][:8]
        facts = [{"field": k, "value": str(v), "from": "json-ld"} for p in src.get("jsonld_product") or []
                 for k, v in p.items() if k not in ("@type", "name", "description")]
        out = {"product_name": src.get("title") or "상품", "description_sentences": sents, "facts": facts, "not_a_product_page": False}
        usage = {"calls": 0, "cost_usd": 0.0}
    else:
        from llm import call_json, client, new_usage, MODEL, PRICE_IN, PRICE_OUT
        usage = new_usage()
        payload = {"title": src.get("title"), "meta": src.get("meta"), "jsonld_product": src.get("jsonld_product"),
                   "page_text": src["text"]}
        if src.get("_pdf"):  # scanned or text-less PDF: let the model read the document itself
            resp = client().messages.create(model=MODEL, max_tokens=8000, system=SYSTEM, messages=[{"role": "user", "content": [
                {"type": "document", "source": {"type": "base64", "media_type": "application/pdf",
                                                "data": base64.b64encode(src["_pdf"]).decode()}},
                {"type": "text", "text": "Extract from this product PDF."}]}],
                output_config={"effort": "low", "format": {"type": "json_schema", "schema": SCHEMA}})
            usage["calls"] += 1
            usage["input_tokens"] += resp.usage.input_tokens
            usage["output_tokens"] += resp.usage.output_tokens
            usage["cost_usd"] += resp.usage.input_tokens * PRICE_IN + resp.usage.output_tokens * PRICE_OUT
            out = json.loads(next(b.text for b in resp.content if b.type == "text"))
        else:
            out = call_json(SYSTEM, json.dumps(payload, ensure_ascii=False), SCHEMA, usage, effort="low")
    hay = _norm(src["text"] + " " + json.dumps(src.get("jsonld_product") or [], ensure_ascii=False))
    verifiable = bool(src["text"].strip())
    kept = [s for s in out["description_sentences"] if not verifiable or _norm(s) in hay]
    dropped = [s for s in out["description_sentences"] if s not in kept]
    facts = {}
    for f in out["facts"]:
        k = re.sub(r"[^\w]+", "_", f["field"].strip().lower()).strip("_") or "fact"  # readable keys, no punctuation
        if k in ID_FIELDS or k.startswith("gtin"):  # catalogue identifiers are not product facts shoppers ask about
            continue
        facts[k] = f["value"] if k not in facts else f"{facts[k]}; {f['value']}"
    return {"name": out["product_name"].strip(), "page_text": " ".join(s.strip() for s in kept), "fact_sheet": facts,
            "dropped_sentences": dropped, "verbatim_checked": verifiable, "not_a_product_page": out["not_a_product_page"],
            "source": {k: v for k, v in src.items() if k not in ("text", "_pdf")}, "cost_usd": round(usage["cost_usd"], 4),
            "_usage": usage}


def run(url: str | None = None, pdf_b64: str | None = None, pdf_name: str = "upload.pdf", mock: bool = False) -> dict:
    src = from_url(url) if url else from_pdf(base64.b64decode(pdf_b64), pdf_name)
    if len(src["text"]) < 80 and not src.get("_pdf") and not src.get("jsonld_product"):
        raise ValueError("페이지에서 글을 거의 읽지 못했습니다. 스크립트로 그리는 페이지이거나 접근이 막힌 것 같습니다. "
                         "설명 글을 직접 붙여 넣어 주세요.")
    r = structure(src, mock)
    r["images_note"] = ("이미지 속 사실은 아직 읽지 않습니다(추후 구축, 규칙 R15). 이미지에만 있는 사실은 AI가 못 보므로 "
                        "진단에서 '없음'으로 나옵니다.") if (src["images"]["count"] or 0) > 0 else None
    return r
