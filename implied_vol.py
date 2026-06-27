"""
Implied Volatility Surface
===========================
Strips implied vols from option prices via Black-Scholes inversion,
fits a vol surface, and visualises smile/skew/term structure.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import norm
from scipy.optimize import brentq
import warnings
warnings.filterwarnings("ignore")

# ── 1. Black-Scholes pricing ──────────────────────────────────────────────────

def bs_call(S, K, T, r, sigma):
    if T <= 0 or sigma <= 0: return max(S - K, 0)
    d1 = (np.log(S/K) + (r + 0.5*sigma**2)*T) / (sigma*np.sqrt(T))
    d2 = d1 - sigma*np.sqrt(T)
    return S*norm.cdf(d1) - K*np.exp(-r*T)*norm.cdf(d2)

def bs_put(S, K, T, r, sigma):
    return bs_call(S, K, T, r, sigma) - S + K*np.exp(-r*T)

# ── 2. Implied vol via Brent root-finding ─────────────────────────────────────

def implied_vol(price, S, K, T, r, option_type="call", tol=1e-6):
    pricer = bs_call if option_type == "call" else bs_put
    intrinsic = max(S - K, 0) if option_type == "call" else max(K - S, 0)
    if price <= intrinsic + 1e-8 or T <= 0:
        return np.nan
    try:
        iv = brentq(lambda s: pricer(S, K, T, r, s) - price,
                    1e-4, 10.0, xtol=tol)
        return iv
    except:
        return np.nan

# ── 3. Generate synthetic vol surface ─────────────────────────────────────────

def generate_option_grid(S=100, r=0.05, seed=42):
    """
    Simulate a realistic vol surface with:
      - Negative skew (puts more expensive than calls)
      - Term structure (vol rises then flattens)
      - ATM vol around 20%
    Replace this with actual market option chain data in production.
    """
    np.random.seed(seed)
    maturities = [0.083, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0]  # years
    moneyness  = np.array([0.80, 0.85, 0.90, 0.95, 1.00, 1.05, 1.10, 1.15, 1.20])

    records = []
    for T in maturities:
        atm_vol = 0.18 + 0.04 * np.exp(-T) + 0.02 * np.random.normal()

        for m in moneyness:
            K = S * m
            # SVI-like skew: negative slope, convex smile
            skew    = -0.08 * (m - 1)
            convex  =  0.15 * (m - 1)**2
            term_adj = 0.02 * np.exp(-T * 0.8)
            sigma = atm_vol + skew + convex + term_adj
            sigma = np.clip(sigma + np.random.normal(0, 0.003), 0.05, 0.80)

            price = bs_call(S, K, T, r, sigma)
            iv    = implied_vol(price, S, K, T, r, "call")
            records.append({
                "S": S, "K": K, "T": T, "r": r,
                "moneyness": m, "market_price": price, "implied_vol": iv
            })
    return pd.DataFrame(records)

# ── 4. Plotting ───────────────────────────────────────────────────────────────

def plot_surface(df):
    fig = plt.figure(figsize=(16, 12))
    fig.suptitle("Implied Volatility Surface\nBlack-Scholes Inversion from Option Prices",
                 fontsize=13, fontweight="bold")

    # ── 3D surface ──
    ax3d = fig.add_subplot(2, 2, 1, projection="3d")
    pivoted = df.pivot_table(index="moneyness", columns="T", values="implied_vol")
    T_grid, M_grid = np.meshgrid(pivoted.columns.values, pivoted.index.values)
    IV_grid = pivoted.values
    surf = ax3d.plot_surface(M_grid, T_grid, IV_grid*100,
                              cmap="RdYlBu_r", alpha=0.85)
    ax3d.set_xlabel("Moneyness (K/S)"); ax3d.set_ylabel("Maturity (yrs)")
    ax3d.set_zlabel("Implied Vol (%)")
    ax3d.set_title("3D Vol Surface"); fig.colorbar(surf, ax=ax3d, shrink=0.5)

    # ── Vol smile by maturity ──
    ax = fig.add_subplot(2, 2, 2)
    colors = plt.cm.plasma(np.linspace(0.1, 0.9, len(df["T"].unique())))
    for i, (T, grp) in enumerate(df.groupby("T")):
        grp_s = grp.sort_values("moneyness").dropna(subset=["implied_vol"])
        ax.plot(grp_s["moneyness"], grp_s["implied_vol"]*100,
                color=colors[i], lw=1.8, marker="o", ms=4,
                label=f"T={T:.2f}y")
    ax.axvline(1.0, color="black", lw=0.8, ls="--", label="ATM")
    ax.set_title("Volatility Smile by Maturity")
    ax.set_xlabel("Moneyness (K/S)"); ax.set_ylabel("Implied Vol (%)")
    ax.legend(fontsize=7, ncol=2); ax.grid(alpha=0.3)

    # ── Term structure at ATM ──
    ax = fig.add_subplot(2, 2, 3)
    near_atm_rows = []
    for T, grp in df.groupby("T"):
        idx = (grp["moneyness"] - 1.0).abs().idxmin()
        near_atm_rows.append(grp.loc[idx])
    near_atm = pd.DataFrame(near_atm_rows).reset_index(drop=True)
    ax.plot(near_atm["T"], near_atm["implied_vol"]*100,
            color="#1A4F8A", lw=2, marker="o", ms=6)
    ax.fill_between(near_atm["T"], near_atm["implied_vol"]*100,
                    alpha=0.15, color="#1A4F8A")
    ax.set_title("ATM Vol Term Structure")
    ax.set_xlabel("Maturity (years)"); ax.set_ylabel("ATM Implied Vol (%)")
    ax.grid(alpha=0.3)

    # ── Skew profile ──
    ax = fig.add_subplot(2, 2, 4)
    for i, (T, grp) in enumerate(df.groupby("T")):
        atm_iv = grp.loc[(grp["moneyness"]-1.0).abs().idxmin(), "implied_vol"]
        grp2 = grp.dropna(subset=["implied_vol"]).copy()
        grp2["skew"] = (grp2["implied_vol"] - atm_iv) * 100
        ax.plot(grp2["moneyness"], grp2["skew"],
                color=colors[i], lw=1.5, label=f"T={T:.2f}y")
    ax.axhline(0, color="black", lw=0.8, ls="--")
    ax.axvline(1.0, color="black", lw=0.8, ls="--")
    ax.set_title("Vol Skew (IV − ATM IV)")
    ax.set_xlabel("Moneyness (K/S)"); ax.set_ylabel("Vol Premium (pp)")
    ax.legend(fontsize=7, ncol=2); ax.grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig("implied_vol_surface.png", dpi=150, bbox_inches="tight")
    print("Saved: implied_vol_surface.png")
    plt.close()

# ── 5. Main ───────────────────────────────────────────────────────────────────

def main():
    print("Generating synthetic option grid (simulated market data)...")
    df = generate_option_grid(S=100, r=0.05)

    print(f"Options generated: {len(df)}")
    print(f"IV range: {df['implied_vol'].min()*100:.1f}% – {df['implied_vol'].max()*100:.1f}%")
    print(f"NaN IVs: {df['implied_vol'].isna().sum()}")

    print("\n── ATM Implied Vol Term Structure ─────────────────")
    for T, grp in df.groupby("T"):
        idx = (grp["moneyness"] - 1.0).abs().idxmin()
        row = grp.loc[idx]
        print(f"  T={T:.3f}y  K={row['K']:.1f}  IV={row['implied_vol']*100:.2f}%")

    print("\nGenerating vol surface plots...")
    plot_surface(df)

if __name__ == "__main__":
    main()
