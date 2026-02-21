import numpy as np
import pandas as pd
from scipy.optimize import minimize
def calculate_mean_returns(returns):
    """
    Calculates annualized mean returns.
    """
    return returns.mean() * 252

def calculate_covariance_matrix(returns):
    """
    Calculates annualized covariance matrix.
    """
    return returns.cov() * 252

def portfolio_return(weights, mean_returns):
    """
    Calculates portfolio expected return.
    """
    return np.dot(weights, mean_returns)

def portfolio_volatility(weights, covariance_matrix):
    """
    Calculates portfolio volatility (standard deviation).
    """
    return np.sqrt(np.dot(weights.T, np.dot(covariance_matrix, weights)))


def sharpe_ratio(weights, mean_returns, covariance_matrix, risk_free_rate=0):
    """
    Calculates negative Sharpe ratio (for minimization).
    """
    port_return = portfolio_return(weights, mean_returns)
    port_vol = portfolio_volatility(weights, covariance_matrix)

    return -(port_return - risk_free_rate) / port_vol

def maximize_sharpe_ratio(mean_returns, covariance_matrix, risk_free_rate=0):
    """
    Finds optimal weights that maximize Sharpe ratio.
    """
    num_assets = len(mean_returns)

    # Initial guess: equal weights
    init_guess = np.ones(num_assets) / num_assets

    # Constraint: weights must sum to 1
    constraints = ({
        'type': 'eq',
        'fun': lambda x: np.sum(x) - 1
    })

    # Bounds: weights between 0 and 1 (no short selling)
    bounds = tuple((0, 1) for _ in range(num_assets))

    result = minimize(
        sharpe_ratio,
        init_guess,
        args=(mean_returns, covariance_matrix, risk_free_rate),
        method='SLSQP',
        bounds=bounds,
        constraints=constraints
    )

    return result.x

def generate_random_portfolios(num_portfolios, mean_returns, covariance_matrix):
    """
    Generates random portfolios and returns their returns, volatilities, and weights.
    """
    results = np.zeros((3, num_portfolios))
    weights_record = []

    num_assets = len(mean_returns)

    for i in range(num_portfolios):
        weights = np.random.random(num_assets)
        weights /= np.sum(weights)  # normalize to sum to 1

        weights_record.append(weights)

        port_return = portfolio_return(weights, mean_returns)
        port_vol = portfolio_volatility(weights, covariance_matrix)
        sharpe = port_return / port_vol

        results[0, i] = port_return
        results[1, i] = port_vol
        results[2, i] = sharpe

    return results, weights_record 