# app.py — Formulation Knowledge Base & Recommender (Streamlit)
# -------------------------------------------------------------
# Features
# 1) SQLite-backed database for Brands, Formulations, and Ingredients.
# 2) Browse formulations by Category/Brand/Product Type.
# 3) Suggest typical ingredient list for a selected product type (e.g., Body Wash),
#    learned from your database + embedded best‑practice rules.
# 4) Recommend surfactant systems based on constraints (e.g., sulfate‑free, mildness).
# 5) Add / edit formulations through the UI. Import/Export CSV.
# -------------------------------------------------------------

import os
import json
import sqlite3
from contextlib import closing
from typing import List, Dict, Any

import pandas as pd
import streamlit as st

DB_PATH = "formulations.db"

# ------------------------------
# Database Helpers
# ------------------------------
SCHEMA_SQL = r"""
PRAGMA foreign_keys = ON;

CREATE TABLE IF NOT EXISTS brands (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    name TEXT NOT NULL UNIQUE
);

CREATE TABLE IF NOT EXISTS formulations (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    name TEXT NOT NULL,
    brand_id INTEGER,
    category TEXT NOT NULL,          -- e.g., Skincare, Bodycare, Haircare, Decorative, Fragrance
    product_type TEXT NOT NULL,      -- e.g., Body Wash, Facial Cleanser, Shampoo, Sunscreen
    notes TEXT DEFAULT '',
    FOREIGN KEY (brand_id) REFERENCES brands(id) ON DELETE SET NULL
);

CREATE TABLE IF NOT EXISTS ingredients (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    inci_name TEXT NOT NULL,
    common_name TEXT DEFAULT '',
    function TEXT DEFAULT '',        -- e.g., Surfactant, Humectant, Preservative, Emollient, Active, Polymer, Fragrance, Colorant
    cas TEXT DEFAULT ''
);

CREATE TABLE IF NOT EXISTS formulation_ingredients (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    formulation_id INTEGER NOT NULL,
    ingredient_id INTEGER NOT NULL,
    percentage REAL,                 -- store as % w/w; nullable if unknown
    phase TEXT DEFAULT '',           -- e.g., A, B, C; or Water/Oil/Cool-down
    notes TEXT DEFAULT '',
    FOREIGN KEY (formulation_id) REFERENCES formulations(id) ON DELETE CASCADE,
    FOREIGN KEY (ingredient_id) REFERENCES ingredients(id) ON DELETE CASCADE
);
"""

STARTER_BRANDS = [
    "Hanasui", "Eomma", "Next Level", "Generic"
]

# Minimal starter formulations to make the recommender useful from first run
STARTER_FORMULATIONS = [
    {
        "name": "BW Mild SF", "brand": "Generic", "category": "Bodycare", "product_type": "Body Wash", "notes": "Mild sulfate‑free base",
        "items": [
            {"inci": "Aqua", "common": "Water", "function": "Solvent", "pct": 100-27.0, "phase": "A"},
            {"inci": "Coco-Glucoside", "common": "APG", "function": "Surfactant", "pct": 8.0, "phase": "A"},
            {"inci": "Cocamidopropyl Betaine", "common": "CAPB", "function": "Surfactant", "pct": 6.0, "phase": "A"},
            {"inci": "Glycerin", "common": "Glycerin", "function": "Humectant", "pct": 3.0, "phase": "A"},
            {"inci": "Acrylates Copolymer", "common": "Carbomer-type", "function": "Rheology Modifier", "pct": 0.4, "phase": "B"},
            {"inci": "Sodium Chloride", "common": "Salt", "function": "Viscosity Builder", "pct": 1.0, "phase": "C"},
            {"inci": "Phenoxyethanol, Ethylhexylglycerin", "common": "PE & EHG", "function": "Preservative", "pct": 1.0, "phase": "C"},
            {"inci": "Parfum", "common": "Fragrance", "function": "Fragrance", "pct": 0.5, "phase": "C"},
        ]
    },
    {
        "name": "BW SLES/Betaine", "brand": "Generic", "category": "Bodycare", "product_type": "Body Wash", "notes": "Classic SLES/CAPB",
        "items": [
            {"inci": "Aqua", "common": "Water", "function": "Solvent", "pct": 100-33.5, "phase": "A"},
            {"inci": "Sodium Laureth Sulfate", "common": "SLES 70%", "function": "Surfactant", "pct": 28.0, "phase": "A"},
            {"inci": "Cocamidopropyl Betaine", "common": "CAPB", "function": "Surfactant", "pct": 7.0, "phase": "A"},
            {"inci": "Cocamide MEA", "common": "CMEA", "function": "Foam Booster", "pct": 1.5, "phase": "A"},
            {"inci": "Glycerin", "common": "Glycerin", "function": "Humectant", "pct": 2.0, "phase": "A"},
            {"inci": "Sodium Chloride", "common": "Salt", "function": "Viscosity Builder", "pct": 1.0, "phase": "C"},
            {"inci": "Phenoxyethanol", "common": "PE", "function": "Preservative", "pct": 0.7, "phase": "C"},
            {"inci": "Parfum", "common": "Fragrance", "function": "Fragrance", "pct": 0.3, "phase": "C"}
        ]
    },
    {
        "name": "FW Mild Gel", "brand": "Generic", "category": "Skincare", "product_type": "Facial Cleanser", "notes": "Mild anionic/amphoteric",
        "items": [
            {"inci": "Aqua", "common": "Water", "function": "Solvent", "pct": 100-19.0, "phase": "A"},
            {"inci": "Sodium Lauroyl Sarcosinate", "common": "Sarkosinat", "function": "Surfactant", "pct": 6.0, "phase": "A"},
            {"inci": "Cocamidopropyl Betaine", "common": "CAPB", "function": "Surfactant", "pct": 4.0, "phase": "A"},
            {"inci": "Propylene Glycol", "common": "PG", "function": "Humectant", "pct": 3.0, "phase": "A"},
            {"inci": "Acrylates/C10-30 Alkyl Acrylate Crosspolymer", "common": "Carbomer", "function": "Rheology Modifier", "pct": 0.3, "phase": "B"},
            {"inci": "Sodium Hydroxide", "common": "NaOH", "function": "pH Adjuster", "pct": 0.2, "phase": "C"},
            {"inci": "Phenoxyethanol, Ethylhexylglycerin", "common": "PE & EHG", "function": "Preservative", "pct": 1.0, "phase": "C"},
            {"inci": "Parfum", "common": "Fragrance", "function": "Fragrance", "pct": 0.5, "phase": "C"}
        ]
    }
]


def get_conn():
    return sqlite3.connect(DB_PATH, check_same_thread=False)


def init_db():
    with closing(get_conn()) as conn, conn:
        conn.executescript(SCHEMA_SQL)
        # Seed brands
        existing = {row[0] for row in conn.execute("SELECT name FROM brands")}
        for b in STARTER_BRANDS:
            if b not in existing:
                conn.execute("INSERT INTO brands(name) VALUES (?)", (b,))
        # Seed minimal formulations if empty
        cur = conn.execute("SELECT COUNT(*) FROM formulations")
        if cur.fetchone()[0] == 0:
            # Insert ingredients and formulations
            for f in STARTER_FORMULATIONS:
                brand_id = conn.execute("SELECT id FROM brands WHERE name=?", (f["brand"],)).fetchone()[0]
                conn.execute(
                    "INSERT INTO formulations(name, brand_id, category, product_type, notes) VALUES (?,?,?,?,?)",
                    (f["name"], brand_id, f["category"], f["product_type"], f.get("notes", ""))
                )
                fid = conn.execute("SELECT last_insert_rowid()").fetchone()[0]
                for it in f["items"]:
                    # upsert ingredient by INCI
                    ing = conn.execute("SELECT id FROM ingredients WHERE inci_name=?", (it["inci"],)).fetchone()
                    if ing is None:
                        conn.execute(
                            "INSERT INTO ingredients(inci_name, common_name, function) VALUES (?,?,?)",
                            (it["inci"], it.get("common", ""), it.get("function", ""))
                        )
                        ing_id = conn.execute("SELECT last_insert_rowid()").fetchone()[0]
                    else:
                        ing_id = ing[0]
                    conn.execute(
                        "INSERT INTO formulation_ingredients(formulation_id, ingredient_id, percentage, phase, notes) VALUES (?,?,?,?,?)",
                        (fid, ing_id, it.get("pct"), it.get("phase", ""), it.get("notes", ""))
                    )


# ------------------------------
# Query Helpers
# ------------------------------

def list_categories(conn) -> List[str]:
    q = "SELECT DISTINCT category FROM formulations ORDER BY category"
    return [r[0] for r in conn.execute(q)]


def list_product_types(conn, category: str) -> List[str]:
    q = "SELECT DISTINCT product_type FROM formulations WHERE category=? ORDER BY product_type"
    return [r[0] for r in conn.execute(q, (category,))]


def list_brands(conn) -> List[str]:
    return [r[0] for r in conn.execute("SELECT name FROM brands ORDER BY name")] 


def get_brand_id(conn, name: str) -> int:
    row = conn.execute("SELECT id FROM brands WHERE name=?", (name,)).fetchone()
    if row:
        return row[0]
    conn.execute("INSERT INTO brands(name) VALUES (?)", (name,))
    return conn.execute("SELECT last_insert_rowid()").fetchone()[0]


def search_formulations(conn, category: str|None, product_type: str|None, brand: str|None) -> pd.DataFrame:
    base = """
        SELECT f.id, f.name, b.name AS brand, f.category, f.product_type, f.notes
        FROM formulations f LEFT JOIN brands b ON f.brand_id=b.id
        WHERE 1=1
    """
    params = []
    if category:
        base += " AND f.category=?"
        params.append(category)
    if product_type:
        base += " AND f.product_type=?"
        params.append(product_type)
    if brand:
        base += " AND b.name=?"
        params.append(brand)
    base += " ORDER BY f.category, f.product_type, brand, f.name"
    df = pd.read_sql_query(base, conn, params=params)
    return df


def formulation_detail(conn, fid: int) -> pd.DataFrame:
    q = """
        SELECT i.inci_name AS INCI, i.common_name AS Common, i.function AS Function,
               fi.percentage AS Percent, fi.phase AS Phase, fi.notes AS Notes
        FROM formulation_ingredients fi
        JOIN ingredients i ON i.id = fi.ingredient_id
        WHERE fi.formulation_id=?
        ORDER BY CASE WHEN Phase='' THEN 'Z' ELSE Phase END, INCI
    """
    return pd.read_sql_query(q, conn, params=(fid,))


def ingredient_frequency(conn, category: str|None, product_type: str|None) -> pd.DataFrame:
    q = """
        SELECT i.inci_name AS INCI,
               i.common_name AS Common,
               i.function AS Function,
               COUNT(DISTINCT fi.formulation_id) AS Count
        FROM formulation_ingredients fi
        JOIN ingredients i ON i.id = fi.ingredient_id
        JOIN formulations f ON f.id = fi.formulation_id
        WHERE 1=1
    """
    params = []
    if category:
        q += " AND f.category=?"
        params.append(category)
    if product_type:
        q += " AND f.product_type=?"
        params.append(product_type)
    q += " GROUP BY i.inci_name, i.common_name, i.function ORDER BY Count DESC, i.inci_name"
    return pd.read_sql_query(q, conn, params=params)


# ------------------------------
# Embedded Best‑Practice Rules (starter heuristics)
# ------------------------------

BODY_WASH_RULES = {
    "base_structure": [
        ("Water", "Solvent", "q.s. to 100%"),
        ("Primary Surfactant", "Surfactant", "6–18% a.i."),
        ("Co‑surfactant / Amphoteric", "Surfactant", "3–10%"),
        ("Foam Booster / Fatty Amide", "Foam Booster", "0–3%"),
        ("Humectant (Glycerin/PG/Propanediol)", "Humectant", "1–5%"),
        ("Rheology Modifier (Acrylates/Cellulose)", "Rheology", "0.2–1.0%"),
        ("Salt / Electrolyte", "Viscosity", "0–2% (titrate)"),
        ("Preservative", "Preservative", "per supplier"),
        ("Fragrance / Colorant", "Aesthetic", "q.s.")
    ],
    "surfactant_systems": [
        {
            "name": "Classic SLES/CAPB",
            "tags": ["cost‑effective", "medium mildness"],
            "combo": [
                {"inci": "Sodium Laureth Sulfate", "role": "primary", "range": "8–14% a.i."},
                {"inci": "Cocamidopropyl Betaine", "role": "amphoteric", "range": "3–7%"},
                {"inci": "Cocamide MEA (optional)", "role": "foam/viscosity", "range": "0–2%"}
            ]
        },
        {
            "name": "Sulfate‑Free APG/Betaine",
            "tags": ["mild", "green", "sulfate‑free"],
            "combo": [
                {"inci": "Coco‑Glucoside or Decyl Glucoside", "role": "primary", "range": "5–10% a.i."},
                {"inci": "Cocamidopropyl Betaine", "role": "amphoteric", "range": "3–6%"}
            ]
        },
        {
            "name": "Sarcosinate/Betaine (clear gel)",
            "tags": ["mild", "clarity"],
            "combo": [
                {"inci": "Sodium Lauroyl Sarcosinate", "role": "primary", "range": "5–10% a.i."},
                {"inci": "Cocamidopropyl Betaine", "role": "amphoteric", "range": "3–6%"}
            ]
        },
        {
            "name": "AOS/CAPB (high foam)",
            "tags": ["high foam", "cost"],
            "combo": [
                {"inci": "Sodium C14‑16 Olefin Sulfonate", "role": "primary", "range": "6–12% a.i."},
                {"inci": "Cocamidopropyl Betaine", "role": "amphoteric", "range": "3–6%"}
            ]
        }
    ]
}

FACIAL_CLEANSER_RULES = {
    "base_structure": [
        ("Water", "Solvent", "q.s. to 100%"),
        ("Mild Surfactant (Sarcosinate/Sulfoacetate)", "Surfactant", "4–10% a.i."),
        ("Amphoteric (CAPB)", "Surfactant", "2–5%"),
        ("Humectant", "Humectant", "2–5%"),
        ("Rheology Modifier", "Rheology", "0.2–0.8%"),
        ("pH Adjuster", "pH", "as needed"),
        ("Preservative", "Preservative", "per supplier"),
        ("Fragrance (optional)", "Aesthetic", "q.s.")
    ]
}

RULES_BY_PRODUCT = {
    ("Bodycare", "Body Wash"): BODY_WASH_RULES,
    ("Skincare", "Facial Cleanser"): FACIAL_CLEANSER_RULES,
}


# ------------------------------
# UI Components
# ------------------------------

st.set_page_config(page_title="Formulation Knowledge Base", layout="wide")
st.title("🧪 Formulation Knowledge Base & Recommender")

# Initialize DB on first run
if not os.path.exists(DB_PATH):
    init_db()
else:
    # Ensure schema exists (safe to re-run)
    init_db()

conn = get_conn()

with st.sidebar:
    st.header("Filters")
    categories = ["(All)"] + list_categories(conn)
    sel_cat = st.selectbox("Category", categories)
    sel_cat_q = None if sel_cat == "(All)" else sel_cat

    types = ["(All)"]
    if sel_cat_q:
        types += list_product_types(conn, sel_cat_q)
    sel_ptype = st.selectbox("Product Type", types)
    sel_ptype_q = None if sel_ptype == "(All)" else sel_ptype

    brands = ["(All)"] + list_brands(conn)
    sel_brand = st.selectbox("Brand", brands)
    sel_brand_q = None if sel_brand == "(All)" else sel_brand

    st.markdown("---")
    st.subheader("Surfactant Recommender")
    rec_target = st.selectbox("Target Product", ["Body Wash", "Facial Cleanser"])
    want_sulfate_free = st.checkbox("Sulfate‑free preference")
    want_mild = st.checkbox("Prioritize mildness")
    want_high_foam = st.checkbox("High Foam")


# Browse table
res = search_formulations(conn, sel_cat_q, sel_ptype_q, sel_brand_q)
st.subheader("Formulations")
st.dataframe(res, use_container_width=True, hide_index=True)

# Detail pane
sel_row = st.multiselect("Select a formulation to view details", res["id"].tolist())
if sel_row:
    col1, col2 = st.columns([1,1])
    with col1:
        st.write("**Selected Formulation(s):**")
        st.write(res[res.id.isin(sel_row)][["name","brand","category","product_type","notes"]].reset_index(drop=True))
    with col2:
        for fid in sel_row:
            st.markdown(f"**Ingredients — ID {fid}**")
            st.dataframe(formulation_detail(conn, fid), use_container_width=True, hide_index=True)

# Ingredient frequency insight
st.markdown("---")
st.subheader("Ingredient Frequency (within current filters)")
st.dataframe(ingredient_frequency(conn, sel_cat_q, sel_ptype_q), use_container_width=True, hide_index=True)

# Suggest typical list based on rules + frequency
st.markdown("---")
st.subheader("Typical Ingredient List / Structure")
rule_key = (sel_cat_q or "Bodycare", sel_ptype_q or "Body Wash")
rules = RULES_BY_PRODUCT.get(rule_key)
if rules:
    base = pd.DataFrame(rules["base_structure"], columns=["Component", "Function", "Typical Range"])
    st.write("**Base Structure (guideline)**")
    st.dataframe(base, use_container_width=True, hide_index=True)

    freq = ingredient_frequency(conn, sel_cat_q, sel_ptype_q)
    if not freq.empty:
        st.write("**Commonly Observed Ingredients in Your DB** (sorted by frequency)")
        st.dataframe(freq, use_container_width=True, hide_index=True)
else:
    st.info("No embedded rules for this selection yet. You can still use the frequency table above.")

# Surfactant recommender logic
st.markdown("---")
st.subheader("Recommended Surfactant Systems")
if rec_target == "Body Wash":
    candidates = BODY_WASH_RULES["surfactant_systems"]
    def score_system(sys):
        score = 0
        t = sys["tags"]
        if want_sulfate_free and "sulfate‑free" in t:
            score += 2
        if want_mild and "mild" in t:
            score += 2
        if want_high_foam and "high foam" in t:
            score += 1
        if not want_mild and "cost" in t:
            score += 1
        return score
    ranked = sorted(candidates, key=score_system, reverse=True)
    for sys in ranked:
        with st.expander(f"{sys['name']}  —  tags: {', '.join(sys['tags'])}"):
            st.write(pd.DataFrame(sys["combo"]))
else:
    st.info("Surfactant recommender currently optimized for Body Wash. Select Body Wash to see options.")

# ------------------------------
# Admin: Add/Edit Formulation
# ------------------------------
st.markdown("---")
st.header("Admin — Create / Edit Formulation")
with st.form("new_formulation"):
    colA, colB, colC = st.columns(3)
    with colA:
        f_name = st.text_input("Formulation Name", placeholder="e.g., BW Sensitive 2025-09")
        f_category = st.selectbox("Category", ["Skincare","Bodycare","Haircare","Decorative","Fragrance","Other"], index=1)
        f_ptype = st.text_input("Product Type", value="Body Wash")
    with colB:
        f_brand = st.text_input("Brand", value="Generic")
        f_notes = st.text_area("Notes", height=80)
    with colC:
        st.markdown("**Ingredients** — add as rows below")
        ing_json = st.text_area("Ingredients JSON (list of rows)",
            value=json.dumps([
                {"inci": "Aqua", "common": "Water", "function": "Solvent", "pct": 60.0, "phase": "A"},
                {"inci": "Sodium Laureth Sulfate", "common": "SLES", "function": "Surfactant", "pct": 10.0, "phase": "A"},
                {"inci": "Cocamidopropyl Betaine", "common": "CAPB", "function": "Surfactant", "pct": 5.0, "phase": "A"},
                {"inci": "Glycerin", "common": "Glycerin", "function": "Humectant", "pct": 3.0, "phase": "A"},
                {"inci": "Phenoxyethanol", "common": "PE", "function": "Preservative", "pct": 0.7, "phase": "C"}
            ], indent=2)
        )
    submitted = st.form_submit_button("➕ Save Formulation")

    if submitted:
        try:
            rows = json.loads(ing_json)
            assert isinstance(rows, list), "Ingredients JSON must be a list of row dicts"
            with closing(get_conn()) as c, c:
                bid = get_brand_id(c, f_brand.strip())
                c.execute(
                    "INSERT INTO formulations(name, brand_id, category, product_type, notes) VALUES (?,?,?,?,?)",
                    (f_name.strip(), bid, f_category.strip(), f_ptype.strip(), f_notes.strip())
                )
                new_id = c.execute("SELECT last_insert_rowid()").fetchone()[0]
                for r in rows:
                    inci = str(r.get("inci",""))
                    common = str(r.get("common",""))
                    fn = str(r.get("function",""))
                    pct = r.get("pct")
                    phase = str(r.get("phase",""))
                    notes = str(r.get("notes",""))
                    ing = c.execute("SELECT id FROM ingredients WHERE inci_name=?", (inci,)).fetchone()
                    if ing is None:
                        c.execute("INSERT INTO ingredients(inci_name, common_name, function) VALUES (?,?,?)", (inci, common, fn))
                        ing_id = c.execute("SELECT last_insert_rowid()").fetchone()[0]
                    else:
                        ing_id = ing[0]
                    c.execute(
                        "INSERT INTO formulation_ingredients(formulation_id, ingredient_id, percentage, phase, notes) VALUES (?,?,?,?,?)",
                        (new_id, ing_id, pct, phase, notes)
                    )
            st.success(f"Saved formulation '{f_name}' with {len(rows)} ingredients.")
        except Exception as e:
            st.error(f"Failed to save: {e}")

# ------------------------------
# Import / Export
# ------------------------------
st.markdown("---")
st.header("Import / Export")

colx, coly = st.columns(2)
with colx:
    st.subheader("Export (CSV)")
    # Export flattened view
    q = """
        SELECT f.id AS formulation_id, f.name AS formulation_name, b.name AS brand, f.category, f.product_type,
               i.inci_name, i.common_name, i.function, fi.percentage, fi.phase, fi.notes
        FROM formulations f
        LEFT JOIN brands b ON b.id=f.brand_id
        JOIN formulation_ingredients fi ON fi.formulation_id=f.id
        JOIN ingredients i ON i.id=fi.ingredient_id
        ORDER BY f.id, fi.id
    """
    flat = pd.read_sql_query(q, conn)
    st.download_button("⬇️ Download CSV (flattened)", data=flat.to_csv(index=False).encode('utf-8'), file_name="formulations_flat.csv", mime="text/csv")

with coly:
    st.subheader("Import (CSV)")
    st.caption("Columns required: formulation_name, brand, category, product_type, inci_name, common_name, function, percentage, phase, notes")
    up = st.file_uploader("Upload CSV", type=["csv"]) 
    if up is not None:
        try:
            df = pd.read_csv(up)
            req = {"formulation_name","brand","category","product_type","inci_name","common_name","function","percentage","phase","notes"}
            missing = req - set(map(str, df.columns))
            if missing:
                st.error(f"Missing columns: {sorted(missing)}")
            else:
                rows_added = 0
                with closing(get_conn()) as c, c:
                    # Group rows by formulation
                    for key, g in df.groupby(["formulation_name","brand","category","product_type"], dropna=False):
                        fname, brand, cat, ptype = key
                        bid = get_brand_id(c, str(brand))
                        c.execute(
                            "INSERT INTO formulations(name, brand_id, category, product_type, notes) VALUES (?,?,?,?,?)",
                            (str(fname), bid, str(cat), str(ptype), "")
                        )
                        fid = c.execute("SELECT last_insert_rowid()").fetchone()[0]
                        for _, r in g.iterrows():
                            inci = str(r["inci_name"]) if pd.notna(r["inci_name"]) else ""
                            common = str(r["common_name"]) if pd.notna(r["common_name"]) else ""
                            fn = str(r["function"]) if pd.notna(r["function"]) else ""
                            pct = float(r["percentage"]) if pd.notna(r["percentage"]) else None
                            phase = str(r["phase"]) if pd.notna(r["phase"]) else ""
                            notes = str(r["notes"]) if pd.notna(r["notes"]) else ""
                            ing = c.execute("SELECT id FROM ingredients WHERE inci_name=?", (inci,)).fetchone()
                            if ing is None:
                                c.execute("INSERT INTO ingredients(inci_name, common_name, function) VALUES (?,?,?)", (inci, common, fn))
                                ing_id = c.execute("SELECT last_insert_rowid()").fetchone()[0]
                            else:
                                ing_id = ing[0]
                            c.execute(
                                "INSERT INTO formulation_ingredients(formulation_id, ingredient_id, percentage, phase, notes) VALUES (?,?,?,?,?)",
                                (fid, ing_id, pct, phase, notes)
                            )
                            rows_added += 1
                st.success(f"Imported {rows_added} ingredient rows across {df[['formulation_name','brand']].drop_duplicates().shape[0]} formulations.")
        except Exception as e:
            st.error(f"Failed to import: {e}")

# ------------------------------
# Notes & Disclaimers
# ------------------------------
st.markdown("""
> **Notes**
> - Percentages and ranges are illustrative starting points; always verify regulatory and supplier guidance (BPOM/ASEAN/EU/FDA) and safety assessments for finalization.
> - The recommender uses a combination of your database frequency and embedded heuristics; as you add more real formulations, suggestions will become more tailored to your portfolio (brands/categories).
> - Consider adding more product‑type rules (e.g., Shampoo, Hand Wash, Body Lotion, Sunscreen) inside `RULES_BY_PRODUCT`.
""")
