import os, io, math
import numpy as np
import pandas as pd
import streamlit as st

# ---- Secrets → ENV bridge ----
try:
    os.environ.setdefault("OPENAI_API_KEY", st.secrets.get("OPENAI_API_KEY",""))
except Exception:
    pass

st.set_page_config(page_title="VendorMatcher — RFQ → Best Vendor + Emails", page_icon="🤝", layout="wide")
st.title("🤝 VendorMatcher — RFQ Matching, Scoring & Emails")
st.caption("Upload Items (RFQ) + Vendor Quotes → best vendor per item, scorecards, negotiation emails, and exports. OpenAI optional.")

# ---------------- OpenAI helper (optional) ----------------
def ai_text(prompt: str, system: str = "", temperature: float = 0.6, max_tokens: int = 700):
    key = os.getenv("OPENAI_API_KEY") or st.session_state.get("OPENAI_API_KEY","")
    if not key:
        return None, "Missing OPENAI_API_KEY"
    try:
        from openai import OpenAI, RateLimitError
        client = OpenAI(api_key=key)
        delay = 1.0
        last_err = None
        for _ in range(5):
            try:
                r = client.chat.completions.create(
                    model="gpt-4o-mini",
                    messages=[{"role":"system","content":system},{"role":"user","content":prompt}],
                    temperature=temperature, max_tokens=max_tokens
                )
                return (r.choices[0].message.content or "").strip(), None
            except RateLimitError as e:
                last_err = str(e); import time; time.sleep(delay); delay = min(delay*1.8, 12)
        return None, last_err or "Rate limited"
    except Exception as e:
        return None, str(e)

# ---------------- Helpers ----------------
def fnum(x, nd=2):
    try: return float(x)
    except: return np.nan

def money(x):
    try: return f"Rs {float(x):,.0f}"
    except: return str(x)

def safe_div(a, b):
    try:
        a = float(a); b = float(b)
        return a/b if b else np.nan
    except:
        return np.nan

def score_line(price, best_price, lead_days, best_lead, moq, qty, rating, weights):
    """Higher score is better. Each component 0..1, weighted."""
    # price score (lower better)
    p_score = 0.0
    if price and best_price and price==price and best_price==best_price:
        p_score = max(0.0, min(1.0, best_price/price))
    # lead time (lower better)
    l_score = 0.0
    if lead_days and best_lead and lead_days==lead_days and best_lead==best_lead:
        l_score = max(0.0, min(1.0, best_lead/max(lead_days,1)))
    # MOQ fit (moq <= qty best)
    m_score = 0.0
    if qty and qty==qty:
        if moq!=moq or moq<=0: m_score = 1.0
        elif moq <= qty: m_score = 1.0
        else: m_score = max(0.0, min(1.0, qty/moq))
    # rating (0..5 normalized)
    r_score = 0.0
    if rating==rating:
        r_score = max(0.0, min(1.0, float(rating)/5.0))
    w = weights
    total = (p_score*w["price"] + l_score*w["lead"] + m_score*w["moq"] + r_score*w["rating"]) / max((w["price"]+w["lead"]+w["moq"]+w["rating"]), 1e-6)
    return round(float(total), 4), {"price":p_score, "lead":l_score, "moq":m_score, "rating":r_score}

def fallback_negotiation(vendor, item_name, qty, quote_price, target_price, brand, lang="Mix"):
    en = lang.startswith("English")
    if target_price==target_price:
        if en:
            return (f"Hi {vendor}, thanks for quoting {item_name} x{int(qty)} at {money(quote_price)}. "
                    f"Could you consider {money(target_price)} based on our target and volume? "
                    f"If we align, we can issue PO this week. Thanks — {brand}.")
        return (f"Salam {vendor}, {item_name} x{int(qty)} ke liye aapka rate {money(quote_price)} mila. "
                f"Humara target {money(target_price)} hai volume ke hisaab se. "
                f"Agar possible ho to is week PO finalize kar dein. Shukriya — {brand}.")
    else:
        if en:
            return (f"Hi {vendor}, thanks for the quote for {item_name} x{int(qty)}. "
                    f"Please share your best price and earliest lead time — we plan to place PO this week. — {brand}")
        return (f"Salam {vendor}, {item_name} x{int(qty)} ka best price aur earliest lead time share kar dein. "
                f"Is haftay PO place karna hai. — {brand}")

# ---------------- Sidebar ----------------
with st.sidebar:
    st.header("Settings")
    st.session_state["OPENAI_API_KEY"] = st.text_input("OPENAI_API_KEY (optional)", os.getenv("OPENAI_API_KEY",""), type="password")
    brand = st.text_input("Your company/brand", "TickCom Solutions")
    lang  = st.selectbox("Language", ["Mix (Roman Urdu + English)","English only"], 0)

    st.markdown("---")
    st.subheader("Scoring Weights (0–1 each)")
    price_w = st.number_input("Price weight", 0.0, 1.0, 0.5, 0.05)
    lead_w  = st.number_input("Lead-time weight", 0.0, 1.0, 0.2, 0.05)
    moq_w   = st.number_input("MOQ fit weight", 0.0, 1.0, 0.2, 0.05)
    rate_w  = st.number_input("Rating weight", 0.0, 1.0, 0.1, 0.05)
    weights = {"price":price_w, "lead":lead_w, "moq":moq_w, "rating":rate_w}

    st.markdown("---")
    st.subheader("Price Targets (optional)")
    default_target_pct = st.slider("Target vs quote (counter) %", 0, 40, 12, step=1)
    st.caption("Counter = quote × (1 − %). Only used if target_price not provided.")

# ---------------- Inputs ----------------
st.subheader("1) Upload CSVs")

st.write("**Items (RFQ) CSV — suggested columns:** `sku,item_name,spec,qty,target_price`")
items_file = st.file_uploader("Items CSV", type=["csv"])

st.write("**Vendor Quotes CSV — suggested columns:** `vendor,sku,price,moq,lead_time_days,shipping_per_unit,rating,notes,email`")
quotes_file = st.file_uploader("Vendor Quotes CSV", type=["csv"])

throttle = st.slider("Max rows to process (preview)", 20, 20000, 2000, step=20)

# ---------------- Run ----------------
if items_file and quotes_file and st.button("🚀 Match & Score", type="primary", use_container_width=True):
    items = pd.read_csv(items_file).fillna("")
    quotes = pd.read_csv(quotes_file).fillna("")

    for c in ["sku","item_name","spec","qty","target_price"]:
        if c not in items.columns: items[c] = ""
    for c in ["vendor","sku","price","moq","lead_time_days","shipping_per_unit","rating","notes","email"]:
        if c not in quotes.columns: quotes[c] = ""

    items["qty_num"] = items["qty"].apply(fnum)
    items["target_num"] = items["target_price"].apply(fnum)

    quotes["price_num"] = quotes["price"].apply(fnum)
    quotes["moq_num"] = quotes["moq"].apply(fnum)
    quotes["lead_num"] = quotes["lead_time_days"].apply(fnum)
    quotes["ship_num"] = quotes["shipping_per_unit"].apply(fnum)
    quotes["rating_num"] = quotes["rating"].apply(fnum)

    # Effective unit price = price + shipping_per_unit (if given)
    quotes["unit_effective"] = quotes["price_num"] + quotes["ship_num"].fillna(0)

    # Work per SKU
    rows = []
    for r in items.to_dict(orient="records")[:throttle]:
        sku = str(r.get("sku"))
        qty = r.get("qty_num") if r.get("qty_num")==r.get("qty_num") else np.nan
        target = r.get("target_num")
        qsub = quotes[quotes["sku"].astype(str)==sku].copy()
        if qsub.empty:
            rows.append({**r, "vendor":"—", "unit_effective":"", "moq_num":"", "lead_num":"", "rating_num":"", "fit":"no_quote"})
            continue

        # Best baseline for scoring
        best_price = qsub["unit_effective"].replace([np.inf,-np.inf], np.nan).min()
        best_lead  = qsub["lead_num"].replace([np.inf,-np.inf], np.nan).min()

        for q in qsub.to_dict(orient="records"):
            score, br = score_line(
                price = q.get("unit_effective"),
                best_price = best_price,
                lead_days = q.get("lead_num"),
                best_lead = best_lead,
                moq = q.get("moq_num"),
                qty = qty,
                rating = q.get("rating_num"),
                weights = weights
            )
            rows.append({
                "sku": sku,
                "item_name": r.get("item_name"),
                "spec": r.get("spec"),
                "qty": qty,
                "target_price": target,
                "vendor": q.get("vendor"),
                "email": q.get("email"),
                "unit_price": q.get("price_num"),
                "ship_per_unit": q.get("ship_num"),
                "unit_effective": q.get("unit_effective"),
                "moq": q.get("moq_num"),
                "lead_time_days": q.get("lead_num"),
                "rating": q.get("rating_num"),
                "notes": q.get("notes"),
                "score": score,
                "score_breakdown": br
            })

    out = pd.DataFrame(rows)
    if out.empty:
        st.error("No matches. Check SKUs alignment in both CSVs."); st.stop()

    # Best per SKU
    best = out.sort_values(["sku","score","unit_effective"], ascending=[True,False,True])\
              .groupby("sku").head(1).reset_index(drop=True)

    st.success(f"Matched quotes: {len(out)} rows | Best picks: {len(best)} items")
    tabs = st.tabs(["Best vendors (per item)","All quotes (scored)"])
    with tabs[0]:
        st.dataframe(best[["sku","item_name","qty","vendor","unit_price","ship_per_unit","unit_effective","lead_time_days","moq","rating","score","email","notes"]], use_container_width=True)
    with tabs[1]:
        st.dataframe(out.sort_values(["sku","score"], ascending=[True,False]), use_container_width=True)

    # ---------- Negotiation / Counter email drafts ----------
    st.subheader("✉️ Negotiation / Counter-Offer drafts")
    drafts = []
    with st.spinner("Drafting emails…"):
        for r in best.to_dict(orient="records"):
            vendor = r.get("vendor") or "Supplier"
            item = r.get("item_name") or r.get("sku")
            qty = r.get("qty") or 0
            quoted = r.get("unit_effective")
            target = r.get("target_price")
            if (target!=target or target in ("",None)) and quoted==quoted:
                target = round(float(quoted) * (1 - default_target_pct/100.0), 2)

            key = os.getenv("OPENAI_API_KEY") or st.session_state.get("OPENAI_API_KEY","")
            if key:
                prompt = f"""
Write a concise, polite negotiation email to vendor.
Brand: {brand}
Vendor: {vendor}
Item: {item} (SKU {r.get('sku')})
Qty: {int(qty)}
Quoted unit price: {money(quoted) if quoted==quoted else '—'}
Counter/target unit price: {money(target) if target==target else '—'}
Lead-time quoted: {r.get('lead_time_days') or '—'} days
Tone: professional, friendly. Language: {"Roman Urdu + English mix" if not lang.startswith("English") else "English only"}
Length: 120–200 words. Avoid emojis. End with clear next step.
"""
                txt, err = ai_text(prompt, system="You are a procurement manager.", temperature=0.5, max_tokens=400)
                draft = txt if (txt and not err) else fallback_negotiation(vendor, item, qty, quoted, target, brand, lang)
            else:
                draft = fallback_negotiation(vendor, item, qty, quoted, target, brand, lang)

            drafts.append({
                "sku": r.get("sku"),
                "item_name": item,
                "vendor": vendor,
                "email_to": r.get("email") or "",
                "quoted_unit": quoted,
                "target_unit": target if target==target else "",
                "lead_time_days": r.get("lead_time_days"),
                "draft_email": draft
            })

    dfd = pd.DataFrame(drafts)
    st.dataframe(dfd[["sku","item_name","vendor","email_to","quoted_unit","target_unit","lead_time_days","draft_email"]], use_container_width=True)

    # ---------- Exports ----------
    st.subheader("⬇️ Exports")
    buf1 = io.BytesIO(); best.to_csv(buf1, index=False, encoding="utf-8")
    st.download_button("Best_vendors.csv", buf1.getvalue(), "best_vendors.csv", "text/csv")

    buf2 = io.BytesIO(); out.to_csv(buf2, index=False, encoding="utf-8")
    st.download_button("All_scored_quotes.csv", buf2.getvalue(), "all_scored_quotes.csv", "text/csv")

    buf3 = io.BytesIO(); dfd.to_csv(buf3, index=False, encoding="utf-8")
    st.download_button("Negotiation_emails.csv", buf3.getvalue(), "negotiation_emails.csv", "text/csv")

    # Simple PO draft (CSV)
    po_rows = []
    for r in best.to_dict(orient="records"):
        po_rows.append({
            "vendor": r.get("vendor"),
            "email": r.get("email"),
            "sku": r.get("sku"),
            "item_name": r.get("item_name"),
            "qty": r.get("qty"),
            "unit_price": r.get("unit_effective"),
            "amount": (float(r.get("qty") or 0) * float(r.get("unit_effective") or 0)) if (r.get("unit_effective")==r.get("unit_effective")) else ""
        })
    po = pd.DataFrame(po_rows)
    pobuf = io.BytesIO(); po.to_csv(pobuf, index=False, encoding="utf-8")
    st.download_button("PO_draft.csv", pobuf.getvalue(), "po_draft.csv", "text/csv")

st.markdown("---")
st.subheader("2) CSV formats (copy-paste samples)")
col1, col2 = st.columns(2)
with col1:
    st.markdown("**Items (RFQ)**")
    st.code("""sku,item_name,spec,qty,target_price
SKU-101,USB-C Cable,1m braided,500,190
SKU-202,Phone Case,Silicone for iPhone 14,300,320
SKU-303,Power Bank,10000 mAh,200,2100
""", language="csv")
with col2:
    st.markdown("**Vendor Quotes**")
    st.code("""vendor,sku,price,moq,lead_time_days,shipping_per_unit,rating,notes,email
ABC Imports,SKU-101,210,100,12,20,4.5,In-stock,abc@imports.com
XYZ Traders,SKU-101,195,200,9,25,4.2,New batch next week,sales@xyz.com
ABC Imports,SKU-202,340,100,10,30,4.5,Colors mix,abc@imports.com
Jalal & Co,SKU-202,315,300,14,28,4.8,Premium silicone,jco@jalalco.com
PrimeHub,SKU-303,2200,100,7,60,4.0,Warranty 6 months,hello@primehub.com
""", language="csv")

st.markdown("---")
st.caption("Tip: Weights tune karke apni priority set karein (price vs lead vs MOQ vs rating). Emails ko copy karke directly vendors ko bhej sakte ho.")
