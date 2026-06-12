import streamlit as st
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.gridspec import GridSpec

# ─── Page config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="McCabe-Thiele Distillation Simulator",
    page_icon="⚗️",
    layout="wide",
)

# ─── Custom CSS ────────────────────────────────────────────────────────────────
st.markdown("""
<style>
  @import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Mono:wght@400;600&family=IBM+Plex+Sans:wght@300;400;600&display=swap');

  html, body, [class*="css"] {
    font-family: 'IBM Plex Sans', sans-serif;
    background-color: #0f1117;
    color: #e2e8f0;
  }
  .main { background-color: #0f1117; }
  h1, h2, h3 { font-family: 'IBM Plex Mono', monospace; color: #7dd3c8; }
  .stSlider label, .stSelectbox label { color: #94a3b8 !important; font-size: 0.85rem; letter-spacing: 0.05em; }
  .metric-card {
    background: #1e2433;
    border: 1px solid #2d3748;
    border-left: 3px solid #7dd3c8;
    border-radius: 6px;
    padding: 16px 20px;
    margin-bottom: 12px;
  }
  .metric-value { font-family: 'IBM Plex Mono', monospace; font-size: 2rem; color: #7dd3c8; font-weight: 600; }
  .metric-label { font-size: 0.78rem; color: #64748b; letter-spacing: 0.08em; text-transform: uppercase; margin-top: 2px; }
  .concept-box {
    background: #161b27;
    border: 1px solid #2d3748;
    border-radius: 8px;
    padding: 16px 20px;
    margin-top: 10px;
    font-size: 0.88rem;
    color: #94a3b8;
    line-height: 1.7;
  }
  .concept-box b { color: #7dd3c8; }
  .warning-box {
    background: #2d1f0e;
    border-left: 3px solid #f59e0b;
    border-radius: 4px;
    padding: 10px 16px;
    font-size: 0.84rem;
    color: #fbbf24;
    margin-top: 8px;
  }
  hr { border-color: #2d3748; }
</style>
""", unsafe_allow_html=True)


# ─── VLE Data for Ethanol-Water (x, y mole fractions at 1 atm) ─────────────────
# Source: Perry's Chemical Engineers' Handbook
ETHANOL_VLE_X = np.array([0.0, 0.019, 0.0721, 0.0966, 0.1238, 0.1661, 0.2337,
                           0.2608, 0.3273, 0.3965, 0.5079, 0.5198, 0.5732,
                           0.6763, 0.7472, 0.8943, 1.0])
ETHANOL_VLE_Y = np.array([0.0, 0.17, 0.3891, 0.4375, 0.4704, 0.5089, 0.5445,
                           0.558, 0.583, 0.6122, 0.6564, 0.6599, 0.6841,
                           0.7385, 0.7815, 0.8943, 1.0])


def get_y_eq(x: float) -> float:
    """Interpolate equilibrium y from VLE data."""
    return float(np.interp(x, ETHANOL_VLE_X, ETHANOL_VLE_Y))


def get_x_from_y(y: float) -> float:
    """Inverse interpolation: get x from y on equilibrium curve."""
    return float(np.interp(y, ETHANOL_VLE_Y, ETHANOL_VLE_X))


def rectifying_line(x: float, xD: float, R: float) -> float:
    """y = (R/(R+1))*x + xD/(R+1)"""
    return (R / (R + 1)) * x + xD / (R + 1)


def q_line(x: float, xF: float, q: float) -> float:
    """y = (q/(q-1))*x - xF/(q-1)  [undefined if q==1, handled separately]"""
    if abs(q - 1.0) < 1e-9:
        return None  # vertical line at x = xF
    return (q / (q - 1)) * x - xF / (q - 1)


def find_intersection(xD: float, R: float, xF: float, q: float):
    """Find intersection of rectifying line and q-line."""
    # Rectifying: y = m1*x + b1
    m1 = R / (R + 1)
    b1 = xD / (R + 1)

    if abs(q - 1.0) < 1e-9:
        # q-line is vertical: x = xF
        x_int = xF
        y_int = m1 * x_int + b1
    else:
        m2 = q / (q - 1)
        b2 = -xF / (q - 1)
        # m1*x + b1 = m2*x + b2
        if abs(m1 - m2) < 1e-12:
            return None  # parallel
        x_int = (b2 - b1) / (m1 - m2)
        y_int = m1 * x_int + b1

    return x_int, y_int


def stripping_line_from_points(xB: float, x_int: float, y_int: float):
    """Return slope and intercept of stripping operating line."""
    if abs(x_int - xB) < 1e-12:
        return None
    m = (y_int - xB) / (x_int - xB)
    b = xB - m * xB
    return m, b


def stripping_line(x: float, xB: float, x_int: float, y_int: float) -> float:
    result = stripping_line_from_points(xB, x_int, y_int)
    if result is None:
        return xB
    m, b = result
    return m * x + b


def step_stages(xD: float, xB: float, xF: float, R: float, q: float):
    """
    Step off stages using McCabe-Thiele method.
    Returns list of (x, y) points tracing the staircase,
    the number of stages, and the feed stage number.
    """
    intersection = find_intersection(xD, R, xF, q)
    if intersection is None:
        return [], 0, 0

    x_int, y_int = intersection

    steps = []
    x_current = xD
    y_current = xD  # start on y=x (distillate point)

    stages = 0
    feed_stage = None
    in_rectifying = True

    steps.append((x_current, y_current))

    MAX_STAGES = 100
    for _ in range(MAX_STAGES):
        # Step horizontally LEFT to equilibrium curve: find x from y
        x_eq = get_x_from_y(y_current)
        steps.append((x_eq, y_current))
        stages += 1

        if x_eq <= xB:
            break

        # Decide which operating line to use
        # Switch to stripping when x_eq drops below intersection x
        if in_rectifying and x_eq < x_int:
            in_rectifying = False
            if feed_stage is None:
                feed_stage = stages

        # Step vertically DOWN to operating line
        if in_rectifying:
            y_next = rectifying_line(x_eq, xD, R)
        else:
            y_next = stripping_line(x_eq, xB, x_int, y_int)

        steps.append((x_eq, y_next))
        y_current = y_next
        x_current = x_eq

        if x_current <= xB:
            break

    if feed_stage is None:
        feed_stage = stages

    return steps, stages, feed_stage


# ─── App Layout ────────────────────────────────────────────────────────────────
st.markdown("# ⚗️ McCabe-Thiele Distillation Simulator")
st.markdown("<p style='color:#64748b;font-size:0.9rem;margin-top:-10px;'>Ethanol–Water System · Interactive Stage Calculator</p>", unsafe_allow_html=True)
st.markdown("---")

col_sidebar, col_plot, col_results = st.columns([1.1, 2.4, 1.1])

with col_sidebar:
    st.markdown("### 🎛️ Design Parameters")

    st.markdown("<p style='color:#7dd3c8;font-size:0.8rem;letter-spacing:0.1em;text-transform:uppercase;margin-bottom:4px;'>Compositions</p>", unsafe_allow_html=True)
    xF = st.slider("Feed composition xF", 0.05, 0.90, 0.40, 0.01,
                   help="Mole fraction of ethanol in feed")
    xD = st.slider("Distillate composition xD", 0.60, 0.89, 0.80, 0.01,
                   help="Desired purity of top product")
    xB = st.slider("Bottoms composition xB", 0.01, 0.30, 0.05, 0.01,
                   help="Residual ethanol in bottoms")

    st.markdown("<p style='color:#7dd3c8;font-size:0.8rem;letter-spacing:0.1em;text-transform:uppercase;margin-top:16px;margin-bottom:4px;'>Operating Conditions</p>", unsafe_allow_html=True)
    R = st.slider("Reflux ratio R", 0.5, 8.0, 2.0, 0.1,
                  help="L/D — ratio of liquid returned to distillate withdrawn")

    feed_condition = st.selectbox("Feed condition",
                                  ["Saturated liquid (q=1)", "Saturated vapor (q=0)",
                                   "Sub-cooled liquid (q=1.2)", "Superheated vapor (q=-0.2)",
                                   "Partial vapor (q=0.5)"])
    q_map = {
        "Saturated liquid (q=1)": 1.0,
        "Saturated vapor (q=0)": 0.0,
        "Sub-cooled liquid (q=1.2)": 1.2,
        "Superheated vapor (q=-0.2)": -0.2,
        "Partial vapor (q=0.5)": 0.5,
    }
    q = q_map[feed_condition]

    # Validation
    valid = True
    if xB >= xF:
        st.markdown("<div class='warning-box'>⚠️ xB must be less than xF</div>", unsafe_allow_html=True)
        valid = False
    if xF >= xD:
        st.markdown("<div class='warning-box'>⚠️ xF must be less than xD</div>", unsafe_allow_html=True)
        valid = False

    # Minimum reflux ratio estimation
    y_eq_xF = get_y_eq(xF)
    if abs(y_eq_xF - xF) > 1e-6:
        R_min = (xD - y_eq_xF) / (y_eq_xF - xF)
        R_min = max(0.01, R_min)
    else:
        R_min = 0.5

    st.markdown(f"""
    <div class='concept-box' style='margin-top:20px;'>
      <b>Minimum Reflux Ratio</b><br>
      R_min ≈ <span style='color:#7dd3c8;font-family:monospace'>{R_min:.2f}</span><br>
      <span style='font-size:0.8rem;'>Your R = {R:.1f} → {R/R_min:.1f}× R_min</span>
    </div>
    """, unsafe_allow_html=True)

    if R < R_min and valid:
        st.markdown(f"<div class='warning-box'>⚠️ R < R_min ({R_min:.2f}). Separation is impossible at this reflux ratio.</div>", unsafe_allow_html=True)
        valid = False


# ─── Plot ──────────────────────────────────────────────────────────────────────
with col_plot:
    fig = plt.figure(figsize=(8, 7), facecolor='#0f1117')
    ax = fig.add_subplot(111)
    ax.set_facecolor('#161b27')

    x_range = np.linspace(0, 1, 300)
    y_eq_curve = [get_y_eq(x) for x in x_range]

    # Equilibrium curve
    ax.plot(x_range, y_eq_curve, color='#7dd3c8', linewidth=2.2, label='Equilibrium curve', zorder=3)
    # 45° diagonal
    ax.plot([0, 1], [0, 1], color='#475569', linewidth=1, linestyle='--', label='y = x', zorder=2)

    if valid:
        intersection = find_intersection(xD, R, xF, q)
        if intersection:
            x_int, y_int = intersection

            # Rectifying operating line
            x_rect = np.linspace(xB, xD, 200)
            y_rect = [rectifying_line(x, xD, R) for x in x_rect]
            ax.plot(x_rect, y_rect, color='#f59e0b', linewidth=1.8, label='Rectifying line', zorder=3)

            # Stripping operating line
            x_strip = np.linspace(xB, x_int, 200)
            y_strip = [stripping_line(x, xB, x_int, y_int) for x in x_strip]
            ax.plot(x_strip, y_strip, color='#f97316', linewidth=1.8, linestyle='-.', label='Stripping line', zorder=3)

            # q-line
            if abs(q - 1.0) < 1e-9:
                ax.axvline(x=xF, color='#a78bfa', linewidth=1.5, linestyle=':', label='q-line (vertical)', zorder=3)
            else:
                x_qline = np.linspace(max(0, xF - 0.3), min(1, xF + 0.3), 100)
                y_qline = [q_line(x, xF, q) for x in x_qline]
                mask = [0 <= y <= 1 for y in y_qline]
                x_q_plot = [x for x, m in zip(x_qline, mask) if m]
                y_q_plot = [y for y, m in zip(y_qline, mask) if m]
                ax.plot(x_q_plot, y_q_plot, color='#a78bfa', linewidth=1.5, linestyle=':', label='q-line', zorder=3)

            # Staircase steps
            steps, n_stages, feed_stage = step_stages(xD, xB, xF, R, q)
            if steps:
                sx = [p[0] for p in steps]
                sy = [p[1] for p in steps]
                ax.plot(sx, sy, color='#e2e8f0', linewidth=1.2, alpha=0.9, zorder=4, label=f'Stages (n={n_stages})')

            # Key composition markers
            for val, label, color in [(xD, 'xD', '#7dd3c8'), (xF, 'xF', '#a78bfa'), (xB, 'xB', '#f59e0b')]:
                ax.axvline(x=val, color=color, linewidth=0.8, linestyle=':', alpha=0.5)
                ax.plot(val, val, 'o', color=color, markersize=7, zorder=5)
                ax.text(val + 0.01, val - 0.06, label, color=color, fontsize=9, fontfamily='monospace')

    # Styling
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_xlabel('x  (liquid mole fraction, ethanol)', color='#94a3b8', fontsize=10)
    ax.set_ylabel('y  (vapor mole fraction, ethanol)', color='#94a3b8', fontsize=10)
    ax.set_title('McCabe-Thiele Diagram', color='#e2e8f0', fontsize=13, fontfamily='monospace', pad=12)
    ax.tick_params(colors='#64748b', labelsize=8)
    for spine in ax.spines.values():
        spine.set_edgecolor('#2d3748')
    ax.grid(True, color='#1e2d3d', linewidth=0.7, linestyle='--', alpha=0.6)
    legend = ax.legend(facecolor='#1e2433', edgecolor='#2d3748', labelcolor='#94a3b8',
                       fontsize=8.5, loc='upper left')

    plt.tight_layout()
    st.pyplot(fig, use_container_width=True)
    plt.close()


# ─── Results Panel ─────────────────────────────────────────────────────────────
with col_results:
    st.markdown("### 📊 Results")

    if valid:
        steps, n_stages, feed_stage = step_stages(xD, xB, xF, R, q)

        st.markdown(f"""
        <div class='metric-card'>
          <div class='metric-value'>{n_stages}</div>
          <div class='metric-label'>Theoretical Stages</div>
        </div>
        <div class='metric-card'>
          <div class='metric-value'>{feed_stage}</div>
          <div class='metric-label'>Optimal Feed Stage</div>
        </div>
        <div class='metric-card'>
          <div class='metric-value'>{R:.1f}</div>
          <div class='metric-label'>Reflux Ratio</div>
        </div>
        """, unsafe_allow_html=True)

        # Recovery calculation
        # Overall and component mass balance
        # F = D + B, F*xF = D*xD + B*xB → D/F = (xF - xB)/(xD - xB)
        if abs(xD - xB) > 1e-6:
            D_over_F = (xF - xB) / (xD - xB)
            recovery = D_over_F * xD / xF * 100
        else:
            recovery = 0

        st.markdown(f"""
        <div class='metric-card'>
          <div class='metric-value'>{recovery:.1f}%</div>
          <div class='metric-label'>Ethanol Recovery</div>
        </div>
        """, unsafe_allow_html=True)

    else:
        st.markdown("<div class='concept-box'>Fix the parameter errors to see results.</div>", unsafe_allow_html=True)

    # Concept explainers
    st.markdown("---")
    st.markdown("### 📖 Concept Notes")

    with st.expander("What is the reflux ratio?"):
        st.markdown("""
        **R = L/D** — the ratio of liquid returned to the top of the column versus the distillate product withdrawn.

        - **Higher R** → more liquid recycled → better separation → **fewer stages needed**
        - **Cost tradeoff** → higher R means more energy (reboiler duty ↑)
        - **R_min** is the theoretical minimum below which separation is impossible regardless of stages
        - Industry typically operates at **R = 1.1 to 1.5 × R_min**
        """)

    with st.expander("What is the q-line?"):
        st.markdown("""
        The q-line represents the **feed condition** — how much of the feed is liquid vs vapor.

        | q value | Feed condition |
        |---------|---------------|
        | q = 1 | Saturated liquid |
        | q = 0 | Saturated vapor |
        | q > 1 | Sub-cooled liquid |
        | q < 0 | Superheated vapor |
        | 0 < q < 1 | Partial vapor |

        The q-line intersects the rectifying and stripping operating lines — that intersection defines the feed tray location.
        """)

    with st.expander("How is feed stage chosen?"):
        st.markdown("""
        The **optimal feed stage** is where you switch from the rectifying to the stripping operating line during stage stepping.

        Switching **too early or too late** both increase the required number of stages. The McCabe-Thiele method automatically finds the optimal feed stage by switching at the intersection point.
        """)

    with st.expander("Ethanol-water azeotrope"):
        st.markdown("""
        Notice the equilibrium curve crosses the 45° line at around **x = 0.894** (89.4 mol%).

        This is the **azeotrope** — a composition where liquid and vapor have the same composition, so ordinary distillation cannot proceed further.

        This is why pure ethanol (100%) cannot be made by simple distillation alone. Special techniques like **pressure-swing distillation**, **molecular sieves**, or **azeotropic distillation with a third component** (like benzene) are used industrially.

        That's why fuel ethanol (E100) requires extra processing beyond a standard column.
        """)

st.markdown("---")
st.markdown(
    "<p style='text-align:center;color:#334155;font-size:0.78rem;font-family:monospace;'>"
    "McCabe-Thiele Method · Ethanol-Water VLE Data (Perry's) · Built with Streamlit · GEC Thrissur ChemE</p>",
    unsafe_allow_html=True
)
