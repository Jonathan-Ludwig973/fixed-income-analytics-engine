"""
Bond Pricing & Risk Analytics Engine — V5
"""

import scipy.optimize as optimize
from datetime import date, datetime
from dateutil.relativedelta import relativedelta


def parse_date(date_str: str) -> date:
    try:
        return datetime.strptime(date_str.strip(), "%m/%d/%Y").date()
    except ValueError:
        raise ValueError(f"Invalid date format '{date_str}'. Expected MM/DD/YYYY.")


def days_30_360(d1: date, d2: date) -> int:
    y1, m1, d1_ = d1.year, d1.month, min(d1.day, 30)
    y2, m2, d2_ = d2.year, d2.month, d2.day

    if d2_ == 31 and d1_ >= 30:
        d2_ = 30

    return 360 * (y2 - y1) + 30 * (m2 - m1) + (d2_ - d1_)


def compute_coupon_dates(maturity: date, freq: int,
                         settlement: date) -> tuple[date, date]:
    months_per_period = 12 // freq
    coupon_date = maturity

    while coupon_date > settlement:
        prev = coupon_date - relativedelta(months=months_per_period)
        if prev <= settlement:
            next_coupon = coupon_date
            last_coupon = prev
            return last_coupon, next_coupon
        coupon_date = prev

    last_coupon = coupon_date
    next_coupon = coupon_date + relativedelta(months=months_per_period)
    return last_coupon, next_coupon


def compute_accrued_interest(coupon_payment: float, last_coupon: date,
                              next_coupon: date, settlement: date) -> tuple[float, float]:
    days_accrued     = days_30_360(last_coupon, settlement)
    days_in_period   = days_30_360(last_coupon, next_coupon)
    accrual_fraction = days_accrued / days_in_period
    accrued_interest = coupon_payment * accrual_fraction
    w                = 1.0 - accrual_fraction

    return accrued_interest, w


def initialize_bond(price: float, face: float, coupon: float,
                    term: float, freq: int,
                    maturity_date: str = None,
                    settlement_date: str = None) -> dict:
    coupon_decimal      = coupon / 100
    periods             = int(term * freq)
    coupon_payment      = (coupon_decimal * face) / freq
    clean_price_dollars = (price / 100) * face

    bond = {
        "price"               : price,
        "face"                : face,
        "coupon_rate"         : coupon_decimal,
        "term"                : term,
        "freq"                : freq,
        "periods"             : periods,
        "coupon_payment"      : coupon_payment,
        "clean_price_dollars" : clean_price_dollars,
        "settlement_mode"     : False,
        "accrued_interest"    : 0.0,
        "dirty_price_dollars" : clean_price_dollars,
        "w"                   : 1.0,
        "last_coupon"         : None,
        "next_coupon"         : None,
        "maturity_date"       : None,
        "settlement_date"     : None,
    }

    if maturity_date and settlement_date:
        mat  = parse_date(maturity_date)
        sett = parse_date(settlement_date)

        if sett >= mat:
            raise ValueError("Settlement date must be before maturity date.")

        last_coupon, next_coupon = compute_coupon_dates(mat, freq, sett)
        accrued, w               = compute_accrued_interest(
                                       coupon_payment, last_coupon,
                                       next_coupon, sett)
        bond.update({
            "settlement_mode"     : True,
            "accrued_interest"    : accrued,
            "dirty_price_dollars" : clean_price_dollars + accrued,
            "w"                   : w,
            "last_coupon"         : last_coupon,
            "next_coupon"         : next_coupon,
            "maturity_date"       : mat,
            "settlement_date"     : sett,
        })

    return bond


def build_cash_flow_schedule(bond: dict) -> list[dict]:
    schedule = []
    w        = bond["w"]
    freq     = bond["freq"]

    for t in range(1, bond["periods"] + 1):
        is_final = (t == bond["periods"])
        cf       = bond["coupon_payment"] + (bond["face"] if is_final else 0)

        if bond["settlement_mode"]:
            time_years = (w + (t - 1)) / freq
        else:
            time_years = t / freq

        schedule.append({
            "period"    : t,
            "time"      : time_years,
            "cash_flow" : cf
        })

    return schedule


def solve_ytm(bond: dict, cash_flows: list[dict]) -> float:
    target_price = bond["dirty_price_dollars"]
    freq         = bond["freq"]
    w            = bond["w"]

    def price_given_yield(y):
        pv = 0.0
        for i, cf in enumerate(cash_flows):
            exponent = (w + i) if bond["settlement_mode"] else cf["period"]
            pv += cf["cash_flow"] / ((1 + y / freq) ** exponent)
        return pv - target_price

    return optimize.brentq(price_given_yield, 1e-6, 0.50)


def compute_present_values(bond: dict, cash_flows: list[dict],
                           ytm: float) -> list[dict]:
    freq   = bond["freq"]
    w      = bond["w"]
    result = []

    for i, cf in enumerate(cash_flows):
        exponent = (w + i) if bond["settlement_mode"] else cf["period"]
        df       = 1 / ((1 + ytm / freq) ** exponent)
        pv       = cf["cash_flow"] * df

        result.append({
            "period"          : cf["period"],
            "time"            : cf["time"],
            "cash_flow"       : cf["cash_flow"],
            "exponent"        : exponent,
            "discount_factor" : df,
            "present_value"   : pv
        })

    return result


def compute_dirty_price(pv_schedule: list[dict]) -> float:
    return sum(row["present_value"] for row in pv_schedule)


def compute_clean_price(dirty_price: float, accrued_interest: float) -> float:
    return dirty_price - accrued_interest


def compute_macaulay_duration(pv_schedule: list[dict],
                              dirty_price: float) -> float:
    weighted_sum = sum(row["time"] * row["present_value"] for row in pv_schedule)
    return weighted_sum / dirty_price


def compute_modified_duration(macaulay_duration: float, ytm: float,
                               freq: int) -> float:
    return macaulay_duration / (1 + ytm / freq)


def compute_convexity(bond: dict, pv_schedule: list[dict],
                      dirty_price: float, ytm: float) -> float:
    freq         = bond["freq"]
    periodic_ytm = ytm / freq
    w            = bond["w"]

    numerator = sum(
        row["present_value"] * (w + i) * (w + i + 1)
        if bond["settlement_mode"]
        else row["present_value"] * row["period"] * (row["period"] + 1)
        for i, row in enumerate(pv_schedule)
    )

    return numerator / (dirty_price * ((1 + periodic_ytm) ** 2) * (freq ** 2))


def compute_dv01(bond: dict, cash_flows: list[dict],
                 base_price: float, ytm: float) -> float:
    bumped_ytm   = ytm + 0.0001
    bumped_pv    = compute_present_values(bond, cash_flows, bumped_ytm)
    bumped_price = compute_dirty_price(bumped_pv)
    return round(base_price - bumped_price, 6)


def compute_shock_analysis(bond: dict, cash_flows: list[dict],
                            base_price: float, ytm: float,
                            shocks_bps: list[int] = None) -> list[dict]:
    if shocks_bps is None:
        shocks_bps = [-200, -100, -50, -25, 0, 25, 50, 100, 200]

    pv_sched  = compute_present_values(bond, cash_flows, ytm)
    mac_dur   = compute_macaulay_duration(pv_sched, base_price)
    mod_dur   = compute_modified_duration(mac_dur, ytm, bond["freq"])
    convexity = compute_convexity(bond, pv_sched, base_price, ytm)
    scenarios = []

    for shock_bps in shocks_bps:
        dy          = shock_bps / 10000
        shocked_ytm = ytm + dy

        if shocked_ytm <= 0:
            continue

        shocked_pv            = compute_present_values(bond, cash_flows, shocked_ytm)
        shocked_price         = compute_dirty_price(shocked_pv)
        dur_approx_price      = base_price * (1 - mod_dur * dy)
        dur_conv_approx_price = base_price * (1 - mod_dur * dy + 0.5 * convexity * dy ** 2)
        dollar_change         = shocked_price - base_price
        pct_change            = (dollar_change / base_price) * 100
        approx_error          = shocked_price - dur_conv_approx_price

        scenarios.append({
            "shock_bps"              : shock_bps,
            "shocked_ytm_pct"        : round(shocked_ytm * 100, 4),
            "full_reprice"           : round(shocked_price, 4),
            "dur_only_approx"        : round(dur_approx_price, 4),
            "dur_conv_approx"        : round(dur_conv_approx_price, 4),
            "dollar_change"          : round(dollar_change, 4),
            "pct_change"             : round(pct_change, 4),
            "convexity_approx_error" : round(approx_error, 6)
        })

    return scenarios


def build_summary(bond_input: dict) -> dict:
    b           = initialize_bond(**bond_input)
    cash_flows  = build_cash_flow_schedule(b)
    ytm         = solve_ytm(b, cash_flows)
    pv_schedule = compute_present_values(b, cash_flows, ytm)
    dirty_price = compute_dirty_price(pv_schedule)
    clean_price = compute_clean_price(dirty_price, b["accrued_interest"])
    mac_dur     = compute_macaulay_duration(pv_schedule, dirty_price)
    mod_dur     = compute_modified_duration(mac_dur, ytm, b["freq"])
    convexity   = compute_convexity(b, pv_schedule, dirty_price, ytm)
    dv01        = compute_dv01(b, cash_flows, dirty_price, ytm)
    scenarios   = compute_shock_analysis(b, cash_flows, dirty_price, ytm)

    return {
        "bond"       : b,
        "inputs": {
            "price_pct_par"   : b["price"],
            "face_value"      : b["face"],
            "coupon_rate_pct" : b["coupon_rate"] * 100,
            "term_years"      : b["term"],
            "freq"            : b["freq"],
            "periods"         : b["periods"],
            "coupon_payment"  : round(b["coupon_payment"], 4),
            "settlement_mode" : b["settlement_mode"],
            "settlement_date" : b["settlement_date"],
            "maturity_date"   : b["maturity_date"],
            "last_coupon"     : b["last_coupon"],
            "next_coupon"     : b["next_coupon"],
            "w"               : round(b["w"], 6),
        },
        "pricing": {
            "accrued_interest" : round(b["accrued_interest"], 4),
            "clean_price"      : round(clean_price, 4),
            "dirty_price"      : round(dirty_price, 4),
        },
        "risk_metrics": {
            "ytm_pct"           : round(ytm * 100, 4),
            "macaulay_duration" : round(mac_dur, 4),
            "modified_duration" : round(mod_dur, 4),
            "convexity"         : round(convexity, 4),
            "dv01"              : round(dv01, 6),
        },
        "pv_schedule"    : pv_schedule,
        "shock_analysis" : scenarios,
    }


def print_report(summary: dict) -> None:
    SEP  = "=" * 65
    SEP2 = "-" * 65
    b    = summary["bond"]

    print(f"\n{SEP}")
    print("  BOND PRICING & RISK ANALYTICS ENGINE  —  V5")
    print(SEP)

    inp = summary["inputs"]
    print("\n  BOND INPUTS")
    print(SEP2)
    print(f"  {'Market Clean Price (% of par)':<35} {inp['price_pct_par']:.4f}")
    print(f"  {'Face Value':<35} ${inp['face_value']:,.2f}")
    print(f"  {'Annual Coupon Rate':<35} {inp['coupon_rate_pct']:.4f}%")
    print(f"  {'Term (years)':<35} {inp['term_years']}")
    print(f"  {'Payment Frequency':<35} {inp['freq']}x per year")
    print(f"  {'Total Periods':<35} {inp['periods']}")
    print(f"  {'Coupon Payment (per period)':<35} ${inp['coupon_payment']:,.4f}")

    if inp["settlement_mode"]:
        print(f"\n  SETTLEMENT DETAIL  (30/360 Day Count)")
        print(SEP2)
        print(f"  {'Settlement Date':<35} {inp['settlement_date'].strftime('%m/%d/%Y')}")
        print(f"  {'Maturity Date':<35} {inp['maturity_date'].strftime('%m/%d/%Y')}")
        print(f"  {'Last Coupon Date':<35} {inp['last_coupon'].strftime('%m/%d/%Y')}")
        print(f"  {'Next Coupon Date':<35} {inp['next_coupon'].strftime('%m/%d/%Y')}")
        print(f"  {'Fraction of Period Remaining (w)':<35} {inp['w']:.6f}")

    pr = summary["pricing"]
    print(f"\n  PRICING")
    print(SEP2)
    print(f"  {'Accrued Interest':<35} ${pr['accrued_interest']:,.4f}")
    print(f"  {'Clean Price (quoted)':<35} ${pr['clean_price']:,.4f}")
    print(f"  {'Dirty Price (total paid)':<35} ${pr['dirty_price']:,.4f}")

    rm = summary["risk_metrics"]
    print(f"\n  RISK METRICS")
    print(SEP2)
    print(f"  {'Yield to Maturity':<35} {rm['ytm_pct']:.4f}%")
    print(f"  {'Macaulay Duration':<35} {rm['macaulay_duration']:.4f} years")
    print(f"  {'Modified Duration':<35} {rm['modified_duration']:.4f}")
    print(f"  {'Convexity':<35} {rm['convexity']:.4f}")
    print(f"  {'DV01':<35} ${rm['dv01']:.6f}")

    print(f"\n  CASH FLOW SCHEDULE & PRESENT VALUES")
    print(SEP2)
    print(f"  {'Per':<5} {'Time(yr)':<10} {'Cash Flow':>12} "
          f"{'Exponent':>10} {'Disc Factor':>13} {'PV':>12}")
    print(f"  {'-'*5} {'-'*10} {'-'*12} {'-'*10} {'-'*13} {'-'*12}")

    for row in summary["pv_schedule"]:
        print(f"  {row['period']:<5} {row['time']:<10.4f} "
              f"${row['cash_flow']:>10,.2f}  "
              f"{row['exponent']:>9.4f}  "
              f"{row['discount_factor']:>12.6f}  "
              f"${row['present_value']:>10,.4f}")

    print(f"\n  RATE SHOCK SCENARIO ANALYSIS")
    print(SEP2)
    print(f"  {'Shock':>8} {'YTM%':>8} {'Full Price':>11} "
          f"{'Dur Only':>11} {'Dur+Cvx':>11} {'$Change':>10} {'%Change':>9}")
    print(f"  {'-'*8} {'-'*8} {'-'*11} {'-'*11} {'-'*11} {'-'*10} {'-'*9}")

    for s in summary["shock_analysis"]:
        bp_label = f"{s['shock_bps']:+d}bp" if s['shock_bps'] != 0 else "Base"
        print(f"  {bp_label:>8} {s['shocked_ytm_pct']:>7.4f}% "
              f"${s['full_reprice']:>9,.4f} "
              f"${s['dur_only_approx']:>9,.4f} "
              f"${s['dur_conv_approx']:>9,.4f} "
              f"${s['dollar_change']:>+9,.4f} "
              f"{s['pct_change']:>+8.4f}%")

    print(f"\n{SEP}\n")


def prompt_float(label: str, min_val: float = None,
                 max_val: float = None) -> float:
    while True:
        try:
            val = float(input(f"  {label}: ").strip())
            if min_val is not None and val < min_val:
                print(f"  ! Value must be >= {min_val}. Try again.")
                continue
            if max_val is not None and val > max_val:
                print(f"  ! Value must be <= {max_val}. Try again.")
                continue
            return val
        except ValueError:
            print("  ! Please enter a numeric value.")


def prompt_int(label: str, choices: list[int]) -> int:
    while True:
        try:
            val = int(input(f"  {label} {choices}: ").strip())
            if val in choices:
                return val
            print(f"  ! Please choose one of {choices}.")
        except ValueError:
            print("  ! Please enter a whole number.")


def prompt_date(label: str) -> str:
    while True:
        val = input(f"  {label} (MM/DD/YYYY, or press Enter to skip): ").strip()
        if val == "":
            return None
        try:
            parse_date(val)
            return val
        except ValueError:
            print("  ! Invalid date. Use MM/DD/YYYY format.")


def get_user_inputs() -> dict:
    SEP = "=" * 65

    print(f"\n{SEP}")
    print("  BOND PRICING & RISK ANALYTICS ENGINE  —  V5")
    print("  Enter Bond Parameters Below")
    print(SEP)

    price  = prompt_float("Market Clean Price (as % of par, e.g. 99.0)",
                          min_val=0.01, max_val=300.0)
    face   = prompt_float("Face / Par Value (e.g. 1000)",
                          min_val=1.0)
    coupon = prompt_float("Annual Coupon Rate (as %, e.g. 4.75)",
                          min_val=0.0, max_val=30.0)
    term   = prompt_float("Term to Maturity (years, e.g. 10)",
                          min_val=0.1)
    freq   = prompt_int("Payment Frequency (payments per year)",
                        choices=[1, 2, 4, 12])

    print(f"\n  Settlement Date Pricing (optional)")
    print(f"  If you purchased this bond in the secondary market,")
    print(f"  enter the maturity date and settlement date to account")
    print(f"  for accrued interest and fractional first period.")

    maturity_date   = prompt_date("Maturity Date")
    settlement_date = None

    if maturity_date:
        settlement_date = prompt_date("Settlement Date")

    return {
        "price"           : price,
        "face"            : face,
        "coupon"          : coupon,
        "term"            : term,
        "freq"            : freq,
        "maturity_date"   : maturity_date,
        "settlement_date" : settlement_date,
    }


if __name__ == "__main__":

    # -------------------------------------------------------------------------
    # To run interactively, uncomment the two lines below
    # and comment out the hardcoded bond_input block.
    # -------------------------------------------------------------------------
    # bond_input = get_user_inputs()
    # summary    = build_summary(bond_input)

    bond_input = {
        "price"           : 99.0,
        "face"            : 1000,
        "coupon"          : 4.75,
        "term"            : 10,
        "freq"            : 2,
        "maturity_date"   : "07/15/2034",
        "settlement_date" : "05/27/2026",
    }

    summary = build_summary(bond_input)
    print_report(summary)
