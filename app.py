"""
DAI331 Expo app – Market Basket Analysis ("What do shoppers buy together?")
Run locally:  streamlit run app.py
"""
import numpy as np
import pandas as pd
import networkx as nx
import plotly.graph_objects as go
import streamlit as st
from mlxtend.preprocessing import TransactionEncoder
from mlxtend.frequent_patterns import apriori, association_rules

st.set_page_config(page_title="سلة الجمعية · Market Basket", page_icon="🛒", layout="wide")

BLUE, ORANGE, GREY = "#257de0", "#f47230", "#666666"
OUT_OF_SCOPE = ['bottled beer', 'canned beer', 'brandy', 'liqueur', 'liquor', 'liquor (appetizer)',
                'prosecco', 'red/blush wine', 'rum', 'sparkling wine', 'white wine', 'whisky',
                'pork', 'ham']

st.markdown("""
<style>
.block-container {padding-top: 1.6rem; max-width: 1250px;}
.hero h1 {margin-bottom: 0; font-size: 2.3rem;}
.hero p {color: #666; font-size: 1.05rem; margin-top: .2rem;}
.card {border: 1px solid rgba(128,128,128,.25); border-radius: 14px; padding: 14px 16px; margin-bottom: 10px;}
.card .name {font-size: 1.15rem; font-weight: 600;}
.card .meta {color: #888; font-size: .9rem;}
.bar {height: 8px; border-radius: 4px; background: #257de0; margin-top: 6px;}
.ar {direction: rtl; text-align: right;}
</style>
""", unsafe_allow_html=True)


# ---------- data pipeline (same steps as the notebook) ----------
@st.cache_data
def load_baskets():
    import os
    path = "data/Groceries_dataset.csv" if os.path.exists("data/Groceries_dataset.csv") else "Groceries_dataset.csv"
    df = pd.read_csv(path)
    df["itemDescription"] = df["itemDescription"].str.strip().str.lower()
    df["Date"] = pd.to_datetime(df["Date"], dayfirst=True)
    df = df.drop_duplicates()
    df = df[~df["itemDescription"].isin(OUT_OF_SCOPE)]
    baskets = df.groupby(["Member_number", "Date"])["itemDescription"].apply(lambda s: sorted(set(s)))
    te = TransactionEncoder()
    onehot = pd.DataFrame(te.fit_transform(baskets.tolist()), columns=te.columns_)
    return onehot, len(df)


@st.cache_data
def base_itemsets(_onehot, floor=0.0003):
    return apriori(_onehot, min_support=floor, use_colnames=True)


@st.cache_data
def get_rules(min_support, min_conf, min_lift, _base, key):
    fi = _base[_base["support"] >= min_support]
    if len(fi) == 0:
        return pd.DataFrame()
    r = association_rules(fi, metric="lift", min_threshold=min_lift)
    r = r[r["confidence"] >= min_conf].copy()
    if r.empty:
        return r
    r["If bought"] = r["antecedents"].apply(lambda s: ", ".join(sorted(s)))
    r["Then also"] = r["consequents"].apply(lambda s: ", ".join(sorted(s)))
    return r.sort_values("lift", ascending=False).reset_index(drop=True)


onehot, n_lines = load_baskets()
N = len(onehot)
base = base_itemsets(onehot)
X = onehot.values.astype(np.int32)
co = X.T @ X                                    # co-occurrence counts (product x product)
item_count = np.diag(co)
products = list(onehot.columns)

# ---------- header ----------
st.markdown("""
<div class="hero">
<h1>🛒 What do shoppers buy together?</h1>
<p>Market Basket Analysis on 14,904 real shopping trips · DAI331 Data Mining Project · Abdullah Al-Salem University</p>
</div>
<p class="ar">شنو يشتري الناس مع بعض في الجمعية؟ اختر منتج وشوف شنو ينشرى معاه، وحرّك الإعدادات وشوف شلون تتغير القواعد.</p>
""", unsafe_allow_html=True)

# ---------- sidebar controls ----------
with st.sidebar:
    st.header("⚙️ Thresholds · الإعدادات")
    min_support_pct = st.slider("Minimum support (% of baskets)", 0.05, 1.0, 0.10, 0.05,
                                help="An itemset must appear in at least this share of baskets.")
    min_conf_pct = st.slider("Minimum confidence (%)", 1, 40, 10, 1,
                             help="Of the baskets with A, the share that also contain B.")
    min_lift = st.slider("Minimum lift", 1.0, 2.5, 1.0, 0.1,
                         help="> 1 means bought together more often than by chance.")
    min_support, min_conf = min_support_pct / 100, min_conf_pct / 100
    st.caption(f"Support {min_support_pct:.2f}% ≈ at least **{int(np.ceil(min_support * N))} baskets**.")
    st.divider()
    st.markdown("**Support** = how common · **Confidence** = how reliable · **Lift** = stronger than chance?")

rules = get_rules(min_support, min_conf, min_lift, base, (min_support, min_conf, min_lift))

k1, k2, k3, k4 = st.columns(4)
k1.metric("Shopping trips (baskets)", f"{N:,}")
k2.metric("Products", f"{len(products)}")
k3.metric("Frequent itemsets", f"{int((base['support'] >= min_support).sum()):,}")
k4.metric("Rules found", f"{len(rules):,}")

tab1, tab2, tab3, tab4, tab5 = st.tabs(
    ["🔎 Pick a product", "🕸️ Product network", "📋 All rules", "🎚️ Threshold effect", "ℹ️ About the data"])

# ---------- tab 1: pick a product ----------
with tab1:
    min_count = int(np.ceil(min_support * N))

    def partners(i):
        out = []
        for j, other in enumerate(products):
            if j == i or co[i, j] < min_count:
                continue
            conf = co[i, j] / item_count[i]
            lift = conf / (item_count[j] / N)
            if lift >= max(min_lift, 1.0001):
                out.append((other, co[i, j], conf, lift))
        return sorted(out, key=lambda t: -t[3])

    has_partner = [p for k, p in enumerate(products) if partners(k)]
    options = has_partner + [p for p in products if p not in has_partner]
    c1, c2 = st.columns([1, 2])
    with c1:
        default = options.index("sausage") if "sausage" in has_partner else 0
        pick = st.selectbox(f"Customer puts this in the basket ({len(has_partner)} products have partners):",
                            options, index=default)
        i = products.index(pick)
        st.metric(f"Baskets with {pick}", f"{item_count[i]:,}", f"{item_count[i] / N:.1%} of all trips",
                  delta_color="off")
        st.caption("Uses the support and lift settings; partners are ranked by lift.")
    with c2:
        recs = pd.DataFrame(partners(i), columns=["product", "together", "confidence", "lift"]).head(5)
        st.subheader(f"Shoppers who buy **{pick}** also buy…")
        if recs.empty:
            st.info("No partner product passes the current thresholds. Try lowering support or lift "
                    "in the sidebar · جرّب تقلل الإعدادات")
        for _, r in recs.iterrows():
            st.markdown(f"""
<div class="card"><div class="name">🧺 {r['product']}</div>
<div class="meta">{r['confidence']:.0%} of {pick} baskets also contain it ·
<b>{r['lift']:.2f}×</b> more likely than average · together in {int(r['together'])} baskets</div>
<div class="bar" style="width:{min(100, r['lift'] / 2.5 * 100):.0f}%"></div></div>""",
                        unsafe_allow_html=True)

    # multi-item rules that include the picked product on the left
    if not rules.empty:
        multi = rules[rules["antecedents"].apply(lambda s: pick in s and len(s) > 1)]
        if not multi.empty:
            st.markdown("**Combos:** when the basket already has more than one item")
            st.dataframe(multi[["If bought", "Then also", "support", "confidence", "lift"]].round(4),
                         hide_index=True, width="stretch")

# ---------- tab 2: network ----------
with tab2:
    single = rules[(rules["antecedents"].apply(len) == 1) & (rules["consequents"].apply(len) == 1)] \
        if not rules.empty else rules
    if single.empty:
        st.info("No rules at these thresholds. Lower the support in the sidebar.")
    else:
        top_n = st.slider("Show strongest rules", 5, max(5, min(150, len(single))), min(40, len(single)))
        single = single.head(top_n)
        G = nx.DiGraph()
        for _, r in single.iterrows():
            G.add_edge(r["If bought"], r["Then also"], lift=r["lift"], conf=r["confidence"])
        deg = dict(G.degree())
        hubs = [x for x in G.nodes() if deg[x] >= 4]
        rest = sorted([x for x in G.nodes() if deg[x] < 4], key=lambda x: (next(iter(G.successors(x)), x), x))
        pos = nx.shell_layout(G, nlist=[hubs, rest] if hubs and rest else None, scale=1)
        fig = go.Figure()
        for u, v, d in G.edges(data=True):
            fig.add_annotation(x=pos[v][0], y=pos[v][1], ax=pos[u][0], ay=pos[u][1],
                               xref="x", yref="y", axref="x", ayref="y", showarrow=True,
                               arrowhead=3, arrowsize=1, arrowwidth=1 + 3 * (d["lift"] - 1),
                               arrowcolor="#9dc8f7", standoff=12, startstandoff=10)
        nodes = list(G.nodes())
        fig.add_trace(go.Scatter(
            x=[pos[x][0] for x in nodes], y=[pos[x][1] for x in nodes], mode="markers+text",
            text=nodes, textposition="top center", textfont=dict(size=13, color="#191919"),
            marker=dict(size=[14 + 5 * deg[x] for x in nodes],
                        color=[ORANGE if deg[x] >= 4 else BLUE for x in nodes],
                        line=dict(color="white", width=2)),
            hovertext=[f"<b>{x}</b><br>{deg[x]} links<br>in {item_count[products.index(x)]:,} baskets" for x in nodes],
            hoverinfo="text"))
        fig.update_layout(height=700, showlegend=False, margin=dict(l=10, r=10, t=10, b=10),
                          xaxis=dict(visible=False), yaxis=dict(visible=False),
                          plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)")
        st.plotly_chart(fig, width="stretch")
        st.caption("Arrow A → B: shoppers who buy A are more likely to buy B. Thicker arrow = higher lift. "
                   "Orange = hub product (4+ links, inner ring). Hover a product for details.")

# ---------- tab 3: all rules ----------
with tab3:
    if rules.empty:
        st.info("No rules at these thresholds.")
    else:
        sc = go.Figure(go.Scatter(
            x=rules["support"] * 100, y=rules["confidence"] * 100, mode="markers",
            marker=dict(size=11, color=rules["lift"], colorscale="Blues", cmin=0.8,
                        colorbar=dict(title="Lift"), line=dict(color="white", width=1.5)),
            hovertext=[f"<b>{a} → {c}</b><br>support {s:.2%}<br>confidence {cf:.1%}<br>lift {l:.2f}"
                       for a, c, s, cf, l in zip(rules["If bought"], rules["Then also"], rules["support"],
                                                 rules["confidence"], rules["lift"])],
            hoverinfo="text"))
        sc.update_layout(height=420, xaxis_title="Support (% of baskets)", yaxis_title="Confidence (%)",
                         margin=dict(l=10, r=10, t=10, b=10))
        st.plotly_chart(sc, width="stretch")
        st.dataframe(rules[["If bought", "Then also", "support", "confidence", "lift"]].round(4),
                     hide_index=True, width="stretch", height=380)

# ---------- tab 4: threshold effect ----------
with tab4:
    supports = [0.0005, 0.00075, 0.001, 0.0015, 0.002, 0.003, 0.005]
    lf = go.Figure()
    for c, col, dash in [(0.05, ORANGE, "solid"), (0.10, BLUE, "solid"), (0.15, "#00a888", "dash")]:
        counts = [len(get_rules(s, c, 1.0, base, (s, c, 1.0))) for s in supports]
        lf.add_trace(go.Scatter(x=[s * 100 for s in supports], y=counts, mode="lines+markers",
                                name=f"confidence ≥ {c:.2f}", line=dict(color=col, width=2.5, dash=dash),
                                marker=dict(size=8)))
    lf.add_vline(x=min_support * 100, line_dash="dot", line_color=GREY,
                 annotation_text="your setting", annotation_position="top")
    lf.update_layout(height=430, xaxis_title="Minimum support (% of baskets)",
                     yaxis_title="Number of rules (lift > 1)", margin=dict(l=10, r=10, t=30, b=10),
                     legend=dict(orientation="h", y=1.12))
    st.plotly_chart(lf, width="stretch")
    st.markdown("""
**Why it matters:** a low threshold gives many rules, but some are backed by only a handful of baskets and may
be chance. A high threshold gives reliable rules, but almost none survive, because the average trip has only
about 2–3 products. We chose **0.1% support, 10% confidence**.
<p class="ar">كل ما رفعنا الحد الأدنى للـ support، القواعد تقل بسرعة. اخترنا 0.1% لأنه يوازن بين عدد القواعد وموثوقيتها.</p>
""", unsafe_allow_html=True)

# ---------- tab 5: about ----------
with tab5:
    a, b = st.columns(2)
    with a:
        st.markdown(f"""
#### Pipeline
1. **Load** 38,765 transaction lines (customer, date, product)
2. **Clean:** tidy names, parse dates, drop duplicate lines, remove alcohol and pork (not sold in Kuwaiti co-ops)
   → {n_lines:,} lines
3. **Baskets:** group lines by customer + date → {N:,} shopping trips
4. **Encode:** one True/False column per product
5. **Apriori** → frequent itemsets → **association rules** (support, confidence, lift)
6. **Validate:** row counts reconcile; top rule recomputed by hand matches the library
""")
    with b:
        st.markdown("""
#### Key finding
**Milk + yogurt + sausage** form a strong trio: shoppers with milk and yogurt are about **2.2×** more likely
to buy sausage. A co-op could test a *breakfast bundle* or place sausage next to the dairy fridge.

#### Limitations
* Small baskets (about 2.4 items) → low support, moderate lift
* Association ≠ causation
* Data from a foreign store (2014–2015), broad product categories

**Data:** Groceries Dataset, H. Dedhia, Kaggle
""")
