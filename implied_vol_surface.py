"""
Implied Volatility Surface
============================
Strips implied volatility from European option prices using
Black-Scholes inversion, fits the vol smile, and visualises
the full surface across strikes and maturities.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import norm
from scipy.optimize import brentq
from scipy.interpolate import RectBivariateSpline
import warnings
warnings.filterwarnings("ignore")


# ── 1. BLACK-SCHOLES PRICING ─────────────────────────────────────────────────

def black_scholes(S, K, T, r, sigma, option_type='call'):
    """Black-Scholes price for European option."""
    if T <= 0 or sigma <= 0:
        return max(S - K, 0) if option_type == 'call' else max(K - S, 0)
    d1 = (np.log(S/K) + (r + 0.5*sigma**2)*T) / (sigma*np.sqrt(T))
    d2 = d1 - sigma*np.sqrt(T)
    if option_type == 'call':
        return S*norm.cdf(d1) - K*np.exp(-r*T)*norm.cdf(d2)
    else:
        return K*np.exp(-r*T)*norm.cdf(-d2) - S*norm.cdf(-d1)


def implied_vol(market_price, S, K, T, r, option_type='call', tol=1e-6):
    """Invert BS formula to extract implied vol via Brent's method."""
    intrinsic = max(S - K, 0) if option_type == 'call' else max(K - S, 0)
    if market_price <= intrinsic + 1e-8:
        return np.nan

    def objective(sigma):
        return black_scholes(S, K, T, r, sigma, option_type) - market_price

    try:
        iv = brentq(objective, 1e-6, 10.0, xtol=tol, maxiter=500)
        return iv if 0.01 < iv < 5.0 else np.nan
    except (ValueError, RuntimeError):
        return np.nan


# ── 2. GENERATE REALISTIC OPTIONS MARKET DATA ────────────────────────────────
# Simulate SPX-like vol surface: downward skew + term structure

S = 4800.0    # underlying (SPX ~4800)
r = 0.05      # risk-free rate
q = 0.015     # dividend yield

MATURITIES_DAYS = [7, 14, 30, 60, 90, 120, 180, 252]
MONEYNESS_RANGE = np.linspace(0.80, 1.20, 17)  # K/S from 80% to 120%

def skew_model_iv(K, S, T_years, atm_vol=0.18, skew=-0.15, convexity=0.08,
                  term_alpha=0.3, term_beta=-0.05):
    """
    Parametric vol model with realistic equity skew:
    - ATM vol follows term structure (VIX-like)
    - Skew: downward slope (puts more expensive than calls)
    - Convexity: smile shape (wings are elevated)
    """
    log_m = np.log(K / S)  # log-moneyness
    T_adj = max(T_years, 1/365)

    # Term structure: short-end vol higher (VIX term structure)
    atm_T = atm_vol * (1 + term_alpha * np.exp(term_beta * T_adj * 252))

    # Skew + convexity
    iv = atm_T + skew * log_m + convexity * log_m**2

    # Add small random noise for realism
    noise = np.random.normal(0, 0.002)
    return max(iv + noise, 0.05)


np.random.seed(99)
options_data = []

for days in MATURITIES_DAYS:
    T = days / 252
    for m in MONEYNESS_RANGE:
        K = S * m
        iv_true = skew_model_iv(K, S, T)

        # Price the option at true vol
        opt_type = 'put' if m < 1.0 else 'call'
        price = black_scholes(S, K, T, r, iv_true, opt_type)

        # Add bid-ask spread noise (~0.5% of price)
        price_noisy = price * (1 + np.random.uniform(-0.003, 0.003))

        # Strip implied vol back from noisy price
        iv_stripped = implied_vol(price_noisy, S, K, T, r, opt_type)

        options_data.append({
            'maturity_days': days,
            'T_years': T,
            'strike': K,
            'moneyness': m,
            'log_moneyness': np.log(m),
            'option_type': opt_type,
            'price': price_noisy,
            'iv_true': iv_true,
            'iv_stripped': iv_stripped
        })

df = pd.DataFrame(options_data).dropna(subset=['iv_stripped'])
df = df[df['iv_stripped'].between(0.05, 1.5)]

print("Implied Volatility Surface Analysis")
print("=" * 60)
print(f"Underlying: SPX  |  Spot: {S:,.0f}  |  r: {r:.1%}  |  q: {q:.1%}")
print(f"Maturities: {MATURITIES_DAYS} days")
print(f"Strikes: {int(S*0.80):,} – {int(S*1.20):,} ({len(MONEYNESS_RANGE)} levels)")
print(f"Total options: {len(df)}")
print(f"\nATM Implied Vol by Maturity:")
for days in MATURITIES_DAYS:
    atm = df[(df['maturity_days'] == days) & (df['moneyness'].between(0.98, 1.02))]
    if len(atm) > 0:
        print(f"  {days:>4}d: {atm['iv_stripped'].mean():.2%}")


# ── 3. FIT VOL SURFACE (INTERPOLATION) ──────────────────────────────────────

# Build grid for interpolation
maturity_vals = sorted(df['maturity_days'].unique())
moneyness_vals = sorted(df['moneyness'].unique())

Z = np.zeros((len(moneyness_vals), len(maturity_vals)))
for i, m in enumerate(moneyness_vals):
    for j, T_days in enumerate(maturity_vals):
        subset = df[(df['moneyness'] == m) & (df['maturity_days'] == T_days)]
        Z[i, j] = subset['iv_stripped'].mean() if len(subset) > 0 else np.nan

# Interpolate for smooth surface
from scipy.interpolate import RegularGridInterpolator

valid_mask = ~np.isnan(Z)
Z_clean = Z.copy()
for j in range(Z_clean.shape[1]):
    col = Z_clean[:, j]
    nans = np.isnan(col)
    if nans.any() and (~nans).sum() > 1:
        col[nans] = np.interp(np.where(nans)[0], np.where(~nans)[0], col[~nans])
        Z_clean[:, j] = col

interp = RegularGridInterpolator(
    (moneyness_vals, maturity_vals), Z_clean,
    method='linear', bounds_error=False, fill_value=None
)

# Fine grid for smooth surface plot
M_fine = np.linspace(min(moneyness_vals), max(moneyness_vals), 50)
T_fine = np.linspace(min(maturity_vals), max(maturity_vals), 50)
MM, TT = np.meshgrid(M_fine, T_fine)
pts = np.column_stack([MM.ravel(), TT.ravel()])
ZZ = interp(pts).reshape(MM.shape) * 100  # to percentage


# ── 4. VISUALISATION ─────────────────────────────────────────────────────────

fig = plt.figure(figsize=(16, 12))

# Panel 1: 3D Vol Surface
ax1 = fig.add_subplot(2, 2, 1, projection='3d')
surf = ax1.plot_surface(MM, TT, ZZ, cmap='RdYlGn_r', alpha=0.85, linewidth=0)
ax1.set_xlabel("Moneyness (K/S)", fontsize=9, labelpad=8)
ax1.set_ylabel("Maturity (days)", fontsize=9, labelpad=8)
ax1.set_zlabel("IV (%)", fontsize=9, labelpad=8)
ax1.set_title("Implied Volatility Surface\n(SPX-like)", fontweight='bold')
fig.colorbar(surf, ax=ax1, shrink=0.5, label='IV (%)')

# Panel 2: Vol Smile by maturity (cross-sections)
ax2 = fig.add_subplot(2, 2, 2)
smile_maturities = [30, 90, 180, 252]
smile_colors = ['#1a4f8a', '#2d9e6b', '#e07b39', '#c0392b']
for T_days, col in zip(smile_maturities, smile_colors):
    subset = df[df['maturity_days'] == T_days].sort_values('moneyness')
    ax2.plot(subset['moneyness'] * 100, subset['iv_stripped'] * 100,
             'o-', color=col, linewidth=2, markersize=5,
             label=f'{T_days}d')
ax2.axvline(100, color='black', linewidth=0.8, linestyle='--', alpha=0.5)
ax2.set_xlabel("Moneyness K/S (%)")
ax2.set_ylabel("Implied Volatility (%)")
ax2.set_title("Vol Smile by Maturity\n(Equity Skew Visible)", fontweight='bold')
ax2.legend(title="Maturity", fontsize=9)
ax2.grid(True, alpha=0.3)

# Panel 3: Term structure (ATM vol by maturity)
ax3 = fig.add_subplot(2, 2, 3)
atm_vols = []
for days in MATURITIES_DAYS:
    atm = df[(df['maturity_days'] == days) & (df['moneyness'].between(0.97, 1.03))]
    atm_vols.append(atm['iv_stripped'].mean() * 100 if len(atm) > 0 else np.nan)

ax3.plot(MATURITIES_DAYS, atm_vols, 'o-', color='#1a4f8a', linewidth=2.5, markersize=8)
ax3.fill_between(MATURITIES_DAYS, atm_vols, alpha=0.15, color='#1a4f8a')
for x, y in zip(MATURITIES_DAYS, atm_vols):
    if not np.isnan(y):
        ax3.annotate(f'{y:.1f}%', (x, y), textcoords='offset points',
                     xytext=(0, 10), ha='center', fontsize=8)
ax3.set_xlabel("Maturity (days)")
ax3.set_ylabel("ATM Implied Vol (%)")
ax3.set_title("ATM Volatility Term Structure\n(Short-end elevated = inverted)", fontweight='bold')
ax3.grid(True, alpha=0.3)

# Panel 4: Skew by maturity (25-delta skew proxy)
ax4 = fig.add_subplot(2, 2, 4)
skews = []
for days in MATURITIES_DAYS:
    sub = df[df['maturity_days'] == days].sort_values('moneyness')
    otm_put  = sub[sub['moneyness'].between(0.90, 0.93)]['iv_stripped'].mean()
    otm_call = sub[sub['moneyness'].between(1.07, 1.10)]['iv_stripped'].mean()
    skew_val = (otm_put - otm_call) * 100 if not (np.isnan(otm_put) or np.isnan(otm_call)) else np.nan
    skews.append(skew_val)

bar_colors = ['#c0392b' if (s and s > 0) else '#2d9e6b' for s in skews]
ax4.bar(range(len(MATURITIES_DAYS)), skews, color=bar_colors, alpha=0.8)
ax4.set_xticks(range(len(MATURITIES_DAYS)))
ax4.set_xticklabels([f"{d}d" for d in MATURITIES_DAYS], fontsize=9)
ax4.axhline(0, color='black', linewidth=0.8)
ax4.set_title("Risk-Reversal Skew by Maturity\n(OTM Put IV – OTM Call IV)", fontweight='bold')
ax4.set_ylabel("Skew (vol points)")
ax4.grid(True, alpha=0.3, axis='y')
for i, v in enumerate(skews):
    if v and not np.isnan(v):
        ax4.text(i, v + 0.05, f"{v:.1f}", ha='center', va='bottom', fontsize=8)

fig.suptitle("Implied Volatility Surface Analysis\nSPX-like Options Market | Black-Scholes Inversion | Brent's Method",
             fontsize=13, fontweight='bold')
plt.tight_layout()
plt.savefig("implied_vol_surface.png", dpi=150, bbox_inches='tight')
plt.show()
print("\nChart saved: implied_vol_surface.png")
