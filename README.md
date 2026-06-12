# ⚗️ McCabe-Thiele Distillation Simulator

An interactive web app to simulate binary distillation using the **McCabe-Thiele graphical method**, built with Python and Streamlit.

**System modelled:** Ethanol–Water at 1 atm (using Perry's VLE data)

---

## Features

- **Live McCabe-Thiele diagram** — equilibrium curve, rectifying line, stripping line, q-line, and staircase stage stepping
- **Adjustable parameters** — feed composition (xF), distillate purity (xD), bottoms composition (xB), reflux ratio (R), and feed condition (q)
- **Automatic outputs** — number of theoretical stages, optimal feed stage, ethanol recovery %, minimum reflux ratio
- **Concept explainers** — built-in notes on reflux ratio, q-line, feed stage selection, and the ethanol-water azeotrope

---

## Getting Started

```bash
# Clone the repo
git clone https://github.com/yourusername/mccabe-thiele-simulator

# Install dependencies
pip install streamlit matplotlib numpy

# Run the app
streamlit run app.py
```

Then open `http://localhost:8501` in your browser.

---

## Background: McCabe-Thiele Method

The McCabe-Thiele method is a graphical technique to determine the **number of theoretical stages** required for a given separation in a binary distillation column.

**Key components of the diagram:**
| Element | Description |
|---|---|
| Equilibrium curve | y vs x from VLE data — where vapor and liquid are in equilibrium |
| 45° diagonal (y=x) | Reference line |
| Rectifying operating line | Mass balance above the feed tray: `y = R/(R+1) · x + xD/(R+1)` |
| Stripping operating line | Mass balance below the feed tray |
| q-line | Represents feed condition (liquid, vapor, or mixed) |
| Staircase steps | Each step = one theoretical stage |

**Variables:**
- `xF` — mole fraction of light component (ethanol) in feed
- `xD` — desired distillate purity
- `xB` — bottoms composition
- `R` — reflux ratio (L/D)
- `q` — feed quality (1 = saturated liquid, 0 = saturated vapor)

**Minimum reflux ratio** is estimated from the pinch point at the feed tray intersection. Operating below R_min makes the separation thermodynamically impossible regardless of column height.

**The ethanol-water azeotrope** at ~89.4 mol% is visible where the equilibrium curve crosses the 45° line — explaining why 100% pure ethanol cannot be obtained by simple distillation alone.

---

## Tech Stack

- Python 3.x
- Streamlit — interactive UI
- Matplotlib — diagram rendering
- NumPy — numerical interpolation

---

## References

- Perry's Chemical Engineers' Handbook (VLE data)
- McCabe, W.L., Smith, J.C., Harriott, P. — *Unit Operations of Chemical Engineering*

---

*Built as part of Chemical Engineering coursework at GEC Thrissur.*
