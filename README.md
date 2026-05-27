# fixed-income-analytics-engine
A Python-based fixed income analytics engine for pricing bonds, modeling cash flows, and computing risk metrics — including yield measures, duration, convexity, and scenario-based rate sensitivity analysis.

Bond Pricing & Risk Analytics Engine
A fixed income analytics tool built in Python that prices bonds, computes core risk metrics, and performs rate shock scenario analysis. The engine is designed to handle both coupon-date and secondary market purchases, making it applicable to real-world bond transactions.
________________________________________
Overview
Most bonds are purchased in the secondary market — meaning the buyer acquires the bond between coupon payment dates, not on one. This engine accounts for that reality. Given a bond's market price, coupon, maturity, and settlement date, it computes the full set of analytics a fixed income practitioner would expect: yield to maturity, duration, convexity, DV01, and the price impact of parallel rate shocks across a range of scenarios.
The goal of this project was to build something conceptually rigorous from first principles — not to wrap an existing library, but to implement each metric from its mathematical definition and understand what it measures and why it matters.
________________________________________
Features
•	Numerical YTM Solve — Yield to maturity is solved via scipy.optimize.brentq, which finds the exact root of the price-yield equation. This is more accurate than the textbook approximation formula, which can be off by several basis points depending on the bond's characteristics.
•	Settlement-Date Pricing — Handles bonds purchased mid-coupon-period using the 30/360 day count convention. Computes accrued interest owed to the seller and adjusts all discounting via a fractional first period, consistent with ISMA pricing standards.
•	Clean Price and Dirty Price — The engine distinguishes between the quoted market price (clean) and the total amount paid at settlement (dirty = clean + accrued interest). YTM is solved against the dirty price, which is the actual cash outlay.
•	Macaulay Duration — The present-value-weighted average time to receipt of each cash flow, expressed in years. Represents the bond's effective maturity from a cash flow timing perspective and serves as the theoretical foundation for Modified Duration.
•	Modified Duration — Measures the percentage change in bond price for a 1% (100bp) parallel shift in yield. Derived from Macaulay Duration adjusted for the compounding frequency.
•	Convexity — The second-order measure of price sensitivity to yield changes. Duration provides a linear approximation of the price-yield relationship; convexity captures the curvature. For large rate moves, ignoring convexity causes duration-only estimates to understate the bond's true price change.
•	DV01 (Dollar Value of 01) — The dollar price change resulting from a 1 basis point increase in yield. Computed via full reprice under a bumped yield rather than a duration approximation, which is the institutionally standard methodology.
•	Rate Shock Scenario Analysis — Computes bond price, dollar change, and percentage change across a configurable range of parallel yield curve shocks (default: ±25bp, ±50bp, ±100bp, ±200bp). Each scenario includes three price estimates: a full reprice, a duration-only linear approximation, and a duration-plus-convexity second-order approximation. The comparison between these columns demonstrates directly where and why the linear model breaks down for larger moves.
•	Interactive Input Mode — The engine can be run interactively, prompting the user for all bond parameters at runtime, or with hardcoded inputs for scripted use.
________________________________________
Risk Metrics: The Why
Understanding what each metric measures is as important as computing it. Below is a plain-language explanation of why each metric is included and how a practitioner uses it.
Yield to Maturity (YTM) is the single annualized return an investor earns if the bond is held to maturity and all coupons are reinvested at the same rate. It is the standard basis for comparing bonds across issuers, maturities, and coupon structures. A bond trading at a discount to par will have a YTM above its coupon rate; a bond trading at a premium will have a YTM below it.
Macaulay Duration answers the question: on a present-value-weighted basis, how long does it take to get your money back? A 10-year bond with semi-annual coupons will have a Macaulay Duration shorter than 10 years because cash flows are returned throughout the life of the bond, not only at maturity. Zero-coupon bonds are the one case where Macaulay Duration equals maturity exactly.
Modified Duration converts Macaulay Duration into a direct price sensitivity measure. A Modified Duration of 7.5 means a 100bp rise in yield produces approximately a 7.5% decline in price. It is the primary metric used by portfolio managers to size rate risk and hedge interest rate exposure.
Convexity matters most when yield moves are large. Duration assumes a linear price-yield relationship, but the actual relationship is curved — bond prices fall less than duration predicts when rates rise, and gain more than duration predicts when rates fall. This asymmetry is convexity, and it is always a desirable property for a bondholder. The scenario analysis in this engine quantifies this effect explicitly by including both the duration-only and duration-plus-convexity approximations alongside the full reprice.
DV01 translates Modified Duration into dollar terms per basis point, which is how rate risk is communicated and hedged in practice. A trader managing a portfolio does not think in percentage terms — they think in dollars per basis point. DV01 makes that calculation direct and position-size-aware.
________________________________________
Installation
This project requires Python 3.10 or higher. Install the required dependencies using pip:
pip install scipy python-dateutil
________________________________________
Usage
Hardcoded Input (default)
Open Bond_Engine_V5.py and edit the bond_input dictionary at the bottom of the file:
bond_input = {
    "price"           : 99.0,       # Clean market price as % of par
    "face"            : 1000,       # Par value in dollars
    "coupon"          : 4.75,       # Annual coupon rate as a percentage
    "term"            : 10,         # Years to maturity
    "freq"            : 2,          # Payment frequency (2 = semi-annual)
    "maturity_date"   : "07/15/2034",   # Optional: activates settlement pricing
    "settlement_date" : "05/27/2026",   # Optional: trade settlement date
}
Then run:
python Bond_Engine_V5.py
Interactive Input
To be prompted for inputs at runtime, open Bond_Engine_V5.py and at the bottom of the file, comment out the hardcoded block and uncomment the interactive lines:
bond_input = get_user_inputs()
summary    = build_summary(bond_input)
Then run the script as normal. The program will prompt for each parameter and validate entries before proceeding.
Settlement Date Pricing
Settlement date pricing is activated automatically when both maturity_date and settlement_date are provided. If either is omitted, the engine defaults to coupon-date pricing, assuming no accrued interest.
Dates must be entered in MM/DD/YYYY format.
________________________________________
Sample Output
=================================================================
  BOND PRICING & RISK ANALYTICS ENGINE  —  V5
=================================================================

  BOND INPUTS
-----------------------------------------------------------------
  Market Clean Price (% of par)       99.0000
  Face Value                          $1,000.00
  Annual Coupon Rate                  4.7500%
  Term (years)                        10
  Payment Frequency                   2x per year
  Total Periods                       20
  Coupon Payment (per period)         $23.7500

  SETTLEMENT DETAIL  (30/360 Day Count)
-----------------------------------------------------------------
  Settlement Date                     05/27/2026
  Maturity Date                       07/15/2034
  Last Coupon Date                    01/15/2026
  Next Coupon Date                    07/15/2026
  Fraction of Period Remaining (w)    0.266667

  PRICING
-----------------------------------------------------------------
  Accrued Interest                    $17.4167
  Clean Price (quoted)                $990.0000
  Dirty Price (total paid)            $1,007.4167

  RISK METRICS
-----------------------------------------------------------------
  Yield to Maturity                   4.8806%
  Macaulay Duration                   7.6962 years
  Modified Duration                   7.5129
  Convexity                           68.9853
  DV01                                $0.756513

  RATE SHOCK SCENARIO ANALYSIS
-----------------------------------------------------------------
     Shock     YTM%  Full Price    Dur Only     Dur+Cvx    $Change   %Change
  -------- -------- ----------- ----------- ----------- ---------- ---------
    -200bp  2.8806% $1,173.6659 $1,158.7888 $1,172.6882 $+166.2493 +16.5025%
    -100bp  3.8806% $1,086.6965 $1,083.1027 $1,086.5776 $ +79.2798  +7.8696%
     -50bp  4.3806% $1,046.1431 $1,045.2597 $1,046.1284 $ +38.7264  +3.8441%
     -25bp  4.6306% $1,026.5572 $1,026.3382 $1,026.5554 $ +19.1405  +1.9000%
      Base  4.8806% $1,007.4167 $1,007.4167 $1,007.4167 $  +0.0000  +0.0000%
     +25bp  5.1306% $  988.7105 $  988.4952 $  988.7123 $ -18.7061  -1.8568%
     +50bp  5.3806% $  970.4281 $  969.5736 $  970.4424 $ -36.9886  -3.6716%
    +100bp  5.8806% $  935.0927 $  931.7306 $  935.2055 $ -72.3240  -7.1792%
    +200bp  6.8806% $  869.0647 $  856.0446 $  869.9439 $-138.3519 -13.7333%
=================================================================
________________________________________
Project Structure
bond-pricing-engine/
│
├── Bond_Engine_V5.py        # Annotated version with full inline documentation
├── Bond_Engine_V5_Clean.py  # Clean version without commentary
└── README.md                # This file
________________________________________
Day Count Convention
This engine uses the 30/360 day count convention, which is the standard for U.S. investment-grade corporate bonds and most agency bonds. Under this convention, every month is treated as having 30 days and every year as having 360 days, which eliminates pricing distortions caused by months of unequal length.
U.S. Treasury bonds use the Actual/Actual (ICMA) convention. Support for additional day count conventions is a planned future enhancement.
________________________________________
Planned Enhancements
•	Yield spread calculation over a benchmark Treasury
•	Price-yield curve visualization
•	Actual/Actual day count convention for Treasury pricing
•	Key Rate Duration (sensitivity to shifts at individual points on the yield curve)
•	Horizon / total return analysis
________________________________________
Dependencies
Package	Purpose
scipy	Numerical root-finding for YTM solve
python-dateutil	Month-relative date arithmetic for coupon date generation
________________________________________
Author
Jonathan Ludwig
LinkedIn: https://www.linkedin.com/in/jonathan-ludwig-249142200/
GitHub: https://github.com/Jonathan-Ludwig973
