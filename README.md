# Implied Volatility Surface

Strips implied volatilities from European option prices via Black-Scholes inversion (Brent's method), constructs and visualises a full vol surface across strikes and maturities, and analyses smile, skew, and term structure dynamics.

![Implied Vol Surface](implied_vol_surface.png)

## What this project does

Given a market option price C(S, K, T), finds σ_IV such that:

```
BS_Call(S, K, T, r, σ_IV) = C_market
```

using Brent's root-finding algorithm (guaranteed convergence, no gradient needed).

The vol surface is then constructed across:
- **7 maturities**: 1M, 3M, 6M, 9M, 1Y, 18M, 2Y
- **9 moneyness levels**: 80% to 120% of spot

## Key observations from the surface

- **Negative skew**: out-of-the-money puts (K/S < 1) trade at higher implied vol than OTM calls — reflects demand for downside protection ("crash risk premium")
- **Term structure**: short-dated ATM vol is elevated relative to longer maturities, consistent with near-term uncertainty
- **Smile convexity**: vol is higher at both wings than ATM, capturing tail risk premium on both sides

## How to run

```bash
pip install -r requirements.txt
python implied_vol.py
```

## Using real market data

```python
# SPX options via yfinance (requires options chain access)
import yfinance as yf
spx = yf.Ticker("^SPX")
chain = spx.option_chain("2025-03-21")   # select expiry
calls = chain.calls[["strike","lastPrice","impliedVolatility"]]
```

## Black-Scholes assumptions and limitations

- Constant volatility (violated in practice → vol surface exists)
- No jumps (underestimates short-dated OTM put prices)
- Continuous trading and no transaction costs

Models that fit the surface directly: **SVI (Stochastic Volatility Inspired)**, Heston, SABR — all built on top of the BS inversion framework here.

## Extensions

- SVI parametric fit to the smile for each maturity
- Local volatility surface (Dupire equation)
- Calendar spread arbitrage detection (no-arbitrage conditions)
