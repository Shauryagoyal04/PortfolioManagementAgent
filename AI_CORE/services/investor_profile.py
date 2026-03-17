class InvestorProfile:

    def __init__(self, risk_tolerance, investment_horizon, income_level, liquidity_need):

        self.risk_tolerance = risk_tolerance
        self.investment_horizon = investment_horizon
        self.income_level = income_level
        self.liquidity_need = liquidity_need


    def calculate_risk_score(self):

        score = 0

        # Risk tolerance
        if self.risk_tolerance == "low":
            score += 1
        elif self.risk_tolerance == "medium":
            score += 3
        elif self.risk_tolerance == "high":
            score += 5

        # Investment horizon
        if self.investment_horizon < 3:
            score += 1
        elif self.investment_horizon < 7:
            score += 3
        else:
            score += 5

        # Income level
        if self.income_level == "low":
            score += 1
        elif self.income_level == "medium":
            score += 2
        elif self.income_level == "high":
            score += 3

        # Liquidity need
        if self.liquidity_need == "high":
            score += 1
        elif self.liquidity_need == "medium":
            score += 2
        else:
            score += 3

        return score


    def get_investor_type(self):

        score = self.calculate_risk_score()

        if score <= 6:
            return "Conservative"

        elif score <= 10:
            return "Moderate"

        else:
            return "Aggressive"