from dataclasses import dataclass


@dataclass(frozen=True)
class RiskProfile:
    score: int
    label: str
    description: str


def calculate_risk_profile(
    age: int,
    monthly_income: int,
    risk_level: str,
    duration_years: int,
    goal: str,
) -> RiskProfile:
    score = 0

    if age < 30:
        score += 2
    elif age <= 45:
        score += 1

    if monthly_income >= 150000:
        score += 2
    elif monthly_income >= 75000:
        score += 1

    if duration_years >= 7:
        score += 2
    elif duration_years >= 3:
        score += 1

    score += {"Low": 0, "Medium": 2, "High": 4}[risk_level]
    score += {"Capital protection": 0, "Balanced growth": 1, "Long-term wealth": 2}[goal]

    if score <= 4:
        return RiskProfile(score, "Low", "Capital protection focused with diversified defensive assets.")
    if score <= 8:
        return RiskProfile(score, "Medium", "Balanced growth with a mix of ETFs, quality stocks, and hedges.")
    return RiskProfile(score, "High", "Growth focused with higher equity exposure and controlled defensive allocation.")


def risk_capacity_limits(label: str) -> dict[str, float]:
    return {
        "Low": {"max_single_asset": 0.25, "min_defensive": 0.40, "max_high_risk": 0.10},
        "Medium": {"max_single_asset": 0.30, "min_defensive": 0.20, "max_high_risk": 0.25},
        "High": {"max_single_asset": 0.40, "min_defensive": 0.10, "max_high_risk": 0.45},
    }[label]
