"""Stage 2 UI: Red vs Blue under Bayesian uncertainty.   streamlit run app.py"""
import html

import numpy as np
import plotly.graph_objects as go
import streamlit as st

import engine2 as E

st.set_page_config(page_title="Red vs Blue - Stage 2", layout="wide")

RED, BLUE = "#ef4444", "#3b82f6"
ACTION_COLOR = {"Attack": "#ef4444", "Hold": "#94a3b8", "Defend": "#3b82f6",
                "Withdraw": "#f59e0b", "Counterattack": "#a855f7"}
MUTED = "#94a3b8"

st.markdown("""
<style>
.block-container {padding-top: 2.2rem; max-width: 1240px;}
.hero h1 {font-size: 1.9rem; font-weight: 700; margin: 0 0 .15rem 0; letter-spacing: -.01em;}
.hero p {color: #94a3b8; margin: 0 0 1.1rem 0; font-size: .98rem;}
.stage {display:inline-block; font-size:.72rem; font-weight:700; letter-spacing:.08em; text-transform:uppercase;
        color:#818cf8; background:rgba(129,140,248,.12); border:1px solid rgba(129,140,248,.35);
        padding:.15rem .55rem; border-radius:999px; margin-bottom:.6rem;}
.side-title {font-size:1.05rem; font-weight:700; margin:.1rem 0 .4rem 0;}
.dot {display:inline-block; width:.6rem; height:.6rem; border-radius:50%; margin-right:.45rem;}
.note {color:#94a3b8; font-size:.88rem; margin:.2rem 0 .6rem 0;}
.tbl {width:100%; border-collapse:collapse; font-size:.9rem; margin:.2rem 0 .5rem 0;}
.tbl th {text-align:left; color:#94a3b8; font-weight:600; font-size:.78rem; text-transform:uppercase;
         letter-spacing:.04em; padding:.45rem .6rem; border-bottom:1px solid #2a3350;}
.tbl td {padding:.5rem .6rem; border-bottom:1px solid #1d2540;}
.tbl tr.total td {font-weight:700; border-top:1px solid #2a3350; border-bottom:none; background:rgba(255,255,255,.03);}
.tbl td.best {font-weight:700; color:#34d399;}
.badge {display:inline-block; padding:.1rem .55rem; border-radius:999px; font-size:.8rem; font-weight:600;}
.colhead {font-size:.85rem; font-weight:700; padding:.15rem 0 .35rem 0;}
.rowhead {font-size:.85rem; font-weight:700; padding-top:2.1rem;}
.bar {display:flex; height:.5rem; border-radius:999px; overflow:hidden; margin:.15rem 0 .1rem 0; background:#1d2540;}
.bar span {display:block; height:100%;}
.barlbl {color:#94a3b8; font-size:.76rem; margin-bottom:.7rem;}
[data-testid="stMetricValue"] {font-size: 1.55rem;}
[data-testid="stMetricLabel"] p {color:#94a3b8; font-size:.8rem;}
</style>
""", unsafe_allow_html=True)


# ------------------------------------------------------------------ helpers
def badge(text, color):
    return (f'<span class="badge" style="background:{color}26;color:{color};'
            f'border:1px solid {color}66">{html.escape(text)}</span>')


def side_title(name, color):
    st.markdown(f'<div class="side-title"><span class="dot" style="background:{color}"></span>{name}</div>',
                unsafe_allow_html=True)


def table(headers, rows, total=False, best_cols=None):
    """Small HTML table. `best_cols`: for each row, the set of column indexes to highlight."""
    th = "".join(f"<th>{html.escape(h)}</th>" for h in headers)
    body = ""
    for r, row in enumerate(rows):
        last = total and r == len(rows) - 1
        tds = ""
        for c, cell in enumerate(row):
            cls = ' class="best"' if best_cols and c in best_cols.get(r, ()) else ""
            tds += f"<td{cls}>{cell}</td>"
        body += f'<tr class="{"total" if last else ""}">{tds}</tr>'
    st.markdown(f'<table class="tbl"><thead><tr>{th}</tr></thead><tbody>{body}</tbody></table>',
                unsafe_allow_html=True)


def belief_bar(p):
    cols = ["#818cf8", "#a5b4fc", "#c7d2fe"]
    segs = "".join(f'<span style="width:{v * 100:.1f}%;background:{cols[i]}"></span>' for i, v in enumerate(p))
    lbl = " · ".join(f"{E.LEVELS[i]} {v:.0%}" for i, v in enumerate(p))
    return f'<div class="bar">{segs}</div><div class="barlbl">{lbl}</div>'


def style_fig(fig, height=330):
    fig.update_layout(template="plotly_dark", height=height, paper_bgcolor="rgba(0,0,0,0)",
                      plot_bgcolor="rgba(0,0,0,0)", margin=dict(l=10, r=10, t=30, b=10),
                      legend=dict(orientation="h", y=1.14, x=0), font=dict(size=12))
    fig.update_xaxes(gridcolor="#1d2540", zerolinecolor="#2a3350")
    fig.update_yaxes(gridcolor="#1d2540", zerolinecolor="#2a3350")
    return fig


def show(fig, key):
    st.plotly_chart(fig, key=key, config={"displayModeBar": False})


def fmt(v):
    return f"{v:+.2f}"


# ------------------------------------------------------------------ state
if "cfg" not in st.session_state:
    st.session_state.cfg = E.default_config()
    st.session_state.ver = 0
cfg = st.session_state.cfg


def reset_all():
    for k in list(st.session_state.keys()):
        if k.startswith(("rb_", "br_", "fog", "score_", "pay_")):
            del st.session_state[k]
    st.session_state.cfg = E.default_config()
    st.session_state.ver += 1


# ------------------------------------------------------------------ sidebar
sb = st.sidebar
sb.markdown("### Beliefs")
sb.caption("Each side knows only its own capability. These sliders are what it believes about "
           "the other side. Values are normalised to 100%.")

sb.markdown("**Red's belief about Blue**")
for lvl in E.LEVELS:
    cfg["red_belief"][lvl] = sb.slider(lvl, 0, 100, int(cfg["red_belief"][lvl]), 5, key=f"rb_{lvl}")
sb.markdown("**Blue's belief about Red**")
for lvl in E.LEVELS:
    cfg["blue_belief"][lvl] = sb.slider(lvl, 0, 100, int(cfg["blue_belief"][lvl]), 5, key=f"br_{lvl}")

sb.markdown("### Extra uncertainty")
cfg["fog"] = sb.slider("Fog of war", 0.0, 1.0, float(cfg["fog"]), 0.05, key="fog",
                       help="0 = beliefs exactly as set. 1 = completely unsure: High, Medium and Low "
                            "are equally likely.")
p_blue, p_red = E.beliefs(cfg)
sb.markdown("**Effective belief about Blue (Red)**")
sb.markdown(belief_bar(p_blue), unsafe_allow_html=True)
sb.markdown("**Effective belief about Red (Blue)**")
sb.markdown(belief_bar(p_red), unsafe_allow_html=True)
sb.button("Reset everything to defaults", on_click=reset_all)

# ------------------------------------------------------------------ header
st.markdown('<div class="stage">Stage 2 · Bayesian uncertainty</div>'
            '<div class="hero"><h1>Multi-Agent War Gaming Using Game Theory</h1>'
            '<p>Red (attacker) and Blue (defender) each know only their own capability, '
            'so every decision is made on beliefs.</p></div>', unsafe_allow_html=True)
tiles = st.container()

t_pay, t_eu, t_eq, t_tr, t_sens = st.tabs(
    ["Payoffs", "Expected utility", "Equilibrium", "Strategy transition", "Sensitivity"])

# ------------------------------------------------------------------ 1. payoffs
with t_pay:
    ver = st.session_state.ver
    with st.container(border=True):
        st.markdown("**Capability scores**")
        st.markdown('<div class="note">Scores set the default payoffs: the more Red outscores Blue, '
                    'the better Red does in a fight. You can still edit every payoff below.</div>',
                    unsafe_allow_html=True)
        c = st.columns([1, 1, 1, 1.6])
        for k, lvl in enumerate(E.LEVELS):
            cfg["scores"][lvl] = c[k].number_input(f"{lvl}", value=float(cfg["scores"][lvl]), step=0.5,
                                                   key=f"score_{ver}_{lvl}")
        c[3].markdown("<div style='height:1.7rem'></div>", unsafe_allow_html=True)
        if c[3].button("Regenerate payoffs from scores"):
            cfg["payoffs"] = E.generate_payoffs(cfg["scores"])
            st.session_state.ver += 1
            st.rerun()

    with st.container(border=True):
        st.markdown("**Payoff matrix for one matchup**")
        s1, s2 = st.columns(2)
        rt = s1.radio("Red capability", E.LEVELS, horizontal=True, key="sel_rt")
        bt = s2.radio("Blue capability", E.LEVELS, horizontal=True, key="sel_bt")
        pair = E.pair_name(rt, bt)
        st.markdown('<div class="note">Each cell holds (Red payoff, Blue payoff). A payoff is a score for how '
                    'good the outcome is for that side: higher is better, negative is a loss.</div>',
                    unsafe_allow_html=True)
        w = [1.0, 2, 2, 2]
        head = st.columns(w)
        for k, ba in enumerate(E.BLUE_ACTIONS):
            head[k + 1].markdown(f'<div class="colhead" style="color:{ACTION_COLOR[ba]}">Blue · {ba}</div>',
                                 unsafe_allow_html=True)
        for ra in E.RED_ACTIONS:
            row = st.columns(w)
            row[0].markdown(f'<div class="rowhead" style="color:{ACTION_COLOR[ra]}">Red · {ra}</div>',
                            unsafe_allow_html=True)
            for k, ba in enumerate(E.BLUE_ACTIONS):
                cell = cfg["payoffs"][pair][f"{ra}/{ba}"]
                with row[k + 1]:
                    x, y = st.columns(2)
                    cell[0] = x.number_input("Red", value=float(cell[0]), step=0.5, format="%.1f",
                                             key=f"pay_{ver}_{pair}_{ra}_{ba}_r")
                    cell[1] = y.number_input("Blue", value=float(cell[1]), step=0.5, format="%.1f",
                                             key=f"pay_{ver}_{pair}_{ra}_{ba}_b")

# ------------------------------------------------------------------ analysis
res = E.analyze(cfg)
PR, PB = res["PR"], res["PB"]
eq = res["primary"]
n_eq = len(res["equilibria"])

with tiles:
    m = st.columns(4)
    kb, kr = int(p_blue.argmax()), int(p_red.argmax())
    m[0].metric("Red thinks Blue is most likely", f"{E.LEVELS[kb]} ({p_blue[kb]:.0%})")
    m[1].metric("Blue thinks Red is most likely", f"{E.LEVELS[kr]} ({p_red[kr]:.0%})")
    m[2].metric("Equilibrium", f"Pure · {n_eq} found" if res["kind"] == "pure" else "Approximate")
    m[3].metric("Expected payoff (Red | Blue)", f"{fmt(eq['red_ev'])} | {fmt(eq['blue_ev'])}")


# ------------------------------------------------------------------ 2. expected utility
def eu_section(side):
    red = side == "Red"
    actions = E.RED_ACTIONS if red else E.BLUE_ACTIONS
    opp_actions = E.BLUE_ACTIONS if red else E.RED_ACTIONS
    belief = p_blue if red else p_red
    opp_strat = eq["blue"] if red else eq["red"]
    util = (lambda t: E.red_util(PR, t, opp_strat)) if red else (lambda t: E.blue_util(PB, t, opp_strat))
    with st.container(border=True):
        side_title(side, RED if red else BLUE)
        me = st.radio(f"{side} capability", E.LEVELS, horizontal=True, key=f"eu_{side}")
        i = E.LEVELS.index(me)
        U = util(i)
        eu = E.expected_utility(U, belief)
        left, right = st.columns([1.35, 1])
        with left:
            rows = [[E.LEVELS[j], f"{belief[j]:.0%}", opp_actions[opp_strat[j]]]
                    + [f"{U[j, a]:+.1f}" for a in range(len(actions))] for j in range(3)]
            rows.append(["Expected utility", "100%", ""] + [f"{eu[a]:+.2f}" for a in range(len(actions))])
            table([f"{'Blue' if red else 'Red'} type", "Belief", f"{'Blue' if red else 'Red'} plays"] + actions,
                  rows, total=True, best_cols={3: {3 + int(eu.argmax())}})
            ranked = sorted(range(len(actions)), key=lambda a: -eu[a])
            gap = eu[ranked[0]] - eu[ranked[1]]
            st.markdown(f"{side} ({me}) best action: {badge(actions[ranked[0]], ACTION_COLOR[actions[ranked[0]]])} "
                        f"&nbsp;<span class='note'>ahead of {actions[ranked[1]]} by {gap:.2f}</span>",
                        unsafe_allow_html=True)
        with right:
            fig = go.Figure()
            all_eu = np.array([E.expected_utility(util(t), belief) for t in range(3)])
            for a, name in enumerate(actions):
                fig.add_bar(x=E.LEVELS, y=all_eu[:, a], name=name, marker_color=ACTION_COLOR[name])
            fig.update_layout(barmode="group", yaxis_title="Expected utility",
                              xaxis_title=f"{side} capability")
            show(style_fig(fig, 280), f"eu_chart_{side}")


with t_eu:
    st.markdown('<div class="note">Each type weighs every possible opponent type by its belief and picks the '
                'action with the higher expected utility. The opponent is assumed to follow its equilibrium '
                'strategy.</div>', unsafe_allow_html=True)
    eu_section("Red")
    eu_section("Blue")

# ------------------------------------------------------------------ 3. equilibrium
with t_eq:
    if res["kind"] == "pure":
        msg = (f"Found <b>{n_eq}</b> pure-strategy Bayesian equilibri{'um' if n_eq == 1 else 'a'}."
               + (" Showing the one with the highest combined expected payoff." if n_eq > 1 else ""))
    else:
        msg = (f"No pure-strategy equilibrium exists for these settings. Showing the closest one: no type "
               f"can gain more than <b>{res['epsilon']:.2f}</b> by switching.")
    st.markdown(f'<div class="note">{msg} In an equilibrium every type of both sides plays its best action '
                f'given its belief and the other side\'s strategy, so no type wants to change.</div>',
                unsafe_allow_html=True)
    cl, cr = st.columns(2)
    for col, side, color, actions, strat, interim, prior in (
            (cl, "Red", RED, E.RED_ACTIONS, eq["red"], eq["red_interim"], p_red),
            (cr, "Blue", BLUE, E.BLUE_ACTIONS, eq["blue"], eq["blue_interim"], p_blue)):
        with col, st.container(border=True):
            side_title(side, color)
            rows = [[E.LEVELS[t], f"{prior[t]:.0%}", badge(actions[strat[t]], ACTION_COLOR[actions[strat[t]]]),
                     fmt(interim[t])] for t in range(3)]
            table(["Type", "Likelihood", "Plays", "Expected payoff"], rows)
            st.metric(f"{side} overall expected payoff", fmt(eq["red_ev"] if side == "Red" else eq["blue_ev"]))
    st.markdown('<div class="note">Likelihood is the probability of that type, as believed by the opponent. '
                'Overall expected payoff averages over the types.</div>', unsafe_allow_html=True)
    if n_eq > 1:
        with st.expander(f"All {n_eq} equilibria (High / Medium / Low)"):
            table(["Red strategy", "Blue strategy", "Red payoff", "Blue payoff"],
                  [[E.strategy_text(e["red"], E.RED_ACTIONS), E.strategy_text(e["blue"], E.BLUE_ACTIONS),
                    fmt(e["red_ev"]), fmt(e["blue_ev"])] for e in res["equilibria"]])

# ------------------------------------------------------------------ 4. strategy transition
def transition_panel(side):
    red = side == "Red"
    actions = E.RED_ACTIONS if red else E.BLUE_ACTIONS
    opp = "Blue" if red else "Red"
    belief = p_blue if red else p_red
    opp_strat = eq["blue"] if red else eq["red"]
    with st.container(border=True):
        side_title(side, RED if red else BLUE)
        c1, c2 = st.columns(2)
        me = c1.radio(f"{side} capability", E.LEVELS, horizontal=True, key=f"tr_{side}_t")
        v = c2.selectbox(f"Vary belief that {opp} is", E.LEVELS, key=f"tr_{side}_v")
        i, vi = E.LEVELS.index(me), E.LEVELS.index(v)
        U = E.red_util(PR, i, opp_strat) if red else E.blue_util(PB, i, opp_strat)
        df, sw = E.transition_curve(U, actions, belief, vi)
        best = df[actions].values.argmax(axis=1)
        fig = go.Figure()
        s = 0
        for k in range(1, len(df) + 1):
            if k == len(df) or best[k] != best[s]:
                fig.add_vrect(x0=df.x[s], x1=df.x[min(k, len(df) - 1)], line_width=0, layer="below",
                              fillcolor=ACTION_COLOR[actions[best[s]]], opacity=0.13)
                s = k
        for a in actions:
            fig.add_scatter(x=df.x, y=df[a], name=a, mode="lines", line=dict(color=ACTION_COLOR[a], width=3))
        fig.add_vline(x=belief[vi], line_dash="dot", line_color="#e5e7eb")
        for sp in sw:
            y = float(E.belief_path(belief, vi, sp["x"]) @ U[:, actions.index(sp["to"])])
            fig.add_scatter(x=[sp["x"]], y=[y], mode="markers", showlegend=False,
                            marker=dict(size=11, color="#fff", line=dict(width=2, color="#0b1020")),
                            hovertemplate=f"switch at {sp['x']:.2f}<extra></extra>")
        fig.update_layout(xaxis_title=f"Belief: P({opp} {v})", yaxis_title="Expected utility")
        show(style_fig(fig, 340), f"tr_chart_{side}")
        now = actions[int((belief @ U).argmax())]
        if sw:
            txt = "; ".join(f"{s_['from']} → {s_['to']} at {s_['x']:.2f}" for s_ in sw)
            st.markdown(f'<div class="note">As belief in {opp} {v} rises: <b>{txt}</b>. '
                        f'At the current belief {side} ({me}) plays {badge(now, ACTION_COLOR[now])}.</div>',
                        unsafe_allow_html=True)
        else:
            st.markdown(f'<div class="note">{side} ({me}) plays {badge(now, ACTION_COLOR[now])} '
                        f'whatever its belief about {opp} {v}.</div>', unsafe_allow_html=True)


with t_tr:
    st.markdown('<div class="note">How each side\'s best action changes as its belief moves. Shaded bands show '
                'the best action; white dots mark where it switches; the dotted line is the current belief. '
                'The other two beliefs keep their current proportions.</div>', unsafe_allow_html=True)
    cl, cr = st.columns(2)
    with cl:
        transition_panel("Red")
    with cr:
        transition_panel("Blue")

# ------------------------------------------------------------------ 5. sensitivity
with t_sens:
    with st.container(border=True):
        st.markdown("**Extra uncertainty**")
        st.markdown('<div class="note">The equilibrium is re-solved as fog of war rises from 0 (beliefs as set) '
                    'to 1 (completely unsure).</div>', unsafe_allow_html=True)
        fs = E.fog_sweep(cfg)
        a, b = st.columns([1, 1.15])
        with a:
            fig = go.Figure()
            fig.add_scatter(x=fs.fog, y=fs.red_ev, name="Red", mode="lines", line=dict(color=RED, width=3))
            fig.add_scatter(x=fs.fog, y=fs.blue_ev, name="Blue", mode="lines", line=dict(color=BLUE, width=3))
            fig.add_vline(x=cfg["fog"], line_dash="dot", line_color="#e5e7eb")
            fig.update_layout(xaxis_title="Fog of war", yaxis_title="Equilibrium expected payoff")
            show(style_fig(fig, 300), "fog_chart")
        with b:
            pick = fs.iloc[[0, 5, 10, 15, 20]]
            table(["Fog", "Red (H / M / L)", "Blue (H / M / L)", "Red", "Blue"],
                  [[f"{r.fog:.2f}", r.red_strategy, r.blue_strategy, fmt(r.red_ev), fmt(r.blue_ev)]
                   for r in pick.itertuples()])
            changes = (fs.red_strategy != fs.red_strategy.shift()).sum() + \
                      (fs.blue_strategy != fs.blue_strategy.shift()).sum() - 2
            st.markdown(f'<div class="note">{"The equilibrium strategies stay the same across all fog levels; only payoffs move." if changes == 0 else "The equilibrium strategies change as fog rises."}</div>',
                        unsafe_allow_html=True)

    with st.container(border=True):
        st.markdown("**Where does the best action change?**")
        st.markdown('<div class="note">Every point is a possible belief about the opponent '
                    '(P(High) across, P(Medium) up, P(Low) is the remainder). Colour shows the best action; '
                    'the opponent follows its equilibrium strategy.</div>', unsafe_allow_html=True)
        h1, h2 = st.columns(2)
        who = h1.radio("Player", ["Red", "Blue"], horizontal=True, key="hm_who")
        me = h2.radio("Capability", E.LEVELS, horizontal=True, key="hm_t")
        red = who == "Red"
        actions = E.RED_ACTIONS if red else E.BLUE_ACTIONS
        belief = p_blue if red else p_red
        i = E.LEVELS.index(me)
        U = E.red_util(PR, i, eq["blue"]) if red else E.blue_util(PB, i, eq["red"])
        xs, ys, z = E.best_action_grid(U)
        n = len(actions)
        scale, edges = [], np.linspace(0, 1, n + 1)
        for k, a_ in enumerate(actions):
            scale += [[edges[k], ACTION_COLOR[a_]], [edges[k + 1], ACTION_COLOR[a_]]]
        fig = go.Figure(go.Heatmap(
            x=xs, y=ys, z=z, zmin=-0.5, zmax=n - 0.5, colorscale=scale, xgap=1, ygap=1,
            colorbar=dict(tickvals=list(range(n)), ticktext=actions, thickness=14, len=0.8),
            hovertemplate="P(High) %{x:.2f}<br>P(Medium) %{y:.2f}<extra></extra>"))
        fig.add_scatter(x=[belief[0]], y=[belief[1]], mode="markers", name="current belief",
                        marker=dict(size=13, color="#fff", symbol="x", line=dict(width=2, color="#0b1020")))
        fig.update_layout(xaxis_title=f"P({'Blue' if red else 'Red'} High)",
                          yaxis_title=f"P({'Blue' if red else 'Red'} Medium)")
        show(style_fig(fig, 420), "heatmap")
